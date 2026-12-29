"""Web search, lightweight page reading, and optional isolated Playwright interactive browser plugin."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
from lxml import html as lxml_html

from .config import AppPaths, ConfigManager
from .runtime_setup import (
    IsolatedRuntimeInstaller,
    run_cancellable_call,
    run_subprocess_cancellable,
)

_SSL_TRUSTSTORE_APPLIED = False


def _ensure_system_truststore() -> None:
    """Use Windows/OS root certificates so HTTPS works cleanly inside frozen executables."""
    global _SSL_TRUSTSTORE_APPLIED
    if _SSL_TRUSTSTORE_APPLIED:
        return
    _SSL_TRUSTSTORE_APPLIED = True
    try:
        import truststore  # type: ignore

        truststore.inject_into_ssl()
    except Exception:
        pass


def _is_tls_or_block_error(exc: Exception) -> bool:
    txt = str(exc).lower()
    return (
        isinstance(exc, ssl.SSLError)
        or "certificate_verify_failed" in txt
        or "hostname mismatch" in txt
        or "ssl" in txt
        or "connect" in txt
        or "timed out" in txt
    )

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
}


def find_system_browser() -> str:
    """Detect an existing desktop Chromium-family browser (Edge/Chrome) for interactive fallback."""
    candidates: list[str] = []
    if os.name == "nt":
        for env_key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_key) or ""
            if not base:
                continue
            p = Path(base)
            candidates.extend(
                [
                    str(p / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                    str(p / "Google" / "Chrome" / "Application" / "chrome.exe"),
                ]
            )
    for name in ("msedge", "msedge.exe", "google-chrome", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    for cand in candidates:
        cp = Path(cand)
        if cp.exists() and cp.is_file():
            return str(cp.resolve())
    return ""


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_url(raw_url: str, *, allow_local: bool = False) -> str:
    """Validate URL scheme and guard against SSRF / local-network probing unless explicitly allowed."""
    url = str(raw_url or "").strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{scheme or 'none'}'. Only http and https are allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL hostname is missing.")

    if allow_local:
        return url

    if host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError(
            "Local network URLs are blocked by Web Browser safety settings. "
            "Enable 'Allow local network URLs' in Plugins -> Web Browser if needed."
        )

    # Check literal IP first
    try:
        ipaddress.ip_address(host)
        if _is_disallowed_ip(host):
            raise ValueError(
                "Private or loopback IP addresses are blocked by Web Browser safety settings."
            )
        return url
    except ValueError as exc:
        if "blocked by Web Browser" in str(exc):
            raise

    # Resolve hostname if online DNS is available
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        for info in infos:
            addr = info[4][0]
            # Strip IPv6 scope ID if present
            addr_clean = addr.split("%", 1)[0]
            if _is_disallowed_ip(addr_clean):
                raise ValueError(
                    f"Resolved address ({addr_clean}) is private/loopback and blocked by Web Browser safety settings."
                )
    except socket.gaierror:
        # Let httpx surface network/DNS errors cleanly at fetch time
        pass

    return url


def _extract_readable_html(raw_html: str, base_url: str, max_chars: int = 12000) -> dict[str, Any]:
    if not raw_html or not raw_html.strip():
        return {"title": "", "content": "", "truncated": False, "links": []}
    try:
        doc = lxml_html.fromstring(raw_html)
    except Exception:
        cleaned = re.sub(r"<[^>]+>", " ", raw_html)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return {
            "title": "",
            "content": cleaned[:max_chars],
            "truncated": len(cleaned) > max_chars,
            "links": [],
        }

    title = ""
    t_nodes = doc.xpath("//title")
    if t_nodes:
        title = re.sub(r"\s+", " ", "".join(t_nodes[0].itertext())).strip()

    links: list[dict[str, str]] = []
    seen_hrefs: set[str] = set()
    for a in doc.xpath("//a[@href]"):
        href = str(a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, href)
        if not abs_url.startswith(("http://", "https://")) or abs_url in seen_hrefs:
            continue
        label = re.sub(r"\s+", " ", "".join(a.itertext())).strip()
        if not label:
            continue
        seen_hrefs.add(abs_url)
        links.append({"text": label[:120], "url": abs_url})
        if len(links) >= 15:
            break

    for bad_tag in ("script", "style", "noscript", "svg", "template"):
        for el in doc.xpath(f"//{bad_tag}"):
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)

    body_nodes = doc.xpath("//main | //article") or doc.xpath("//body") or [doc]
    text_parts: list[str] = []
    for node in body_nodes[:2]:
        txt = "\n".join(ln.strip() for ln in node.itertext() if ln and ln.strip())
        if txt:
            text_parts.append(txt)
    full_text = re.sub(r"\n{3,}", "\n\n", "\n\n".join(text_parts)).strip()
    if len(full_text) < 80 and body_nodes[0] is not doc:
        body_fallback = doc.xpath("//body") or [doc]
        full_text = "\n".join(ln.strip() for ln in body_fallback[0].itertext() if ln and ln.strip())
        full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()

    truncated = len(full_text) > max_chars
    return {
        "title": title,
        "content": full_text[:max_chars],
        "truncated": truncated,
        "links": links,
    }


def _clean_ddg_href(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "").lower() and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return href


class WebBrowserManager:
    """Manage lightweight web search/reading and isolated Playwright interactive browser automation."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self.installer = IsolatedRuntimeInstaller("Browser Runtime")
        self._jobs_lock = threading.Lock()
        self._active_jobs = 0

    def _active_runtime_dir(self, cfg: dict[str, Any]) -> Path:
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        if custom:
            return Path(custom)
        return self.paths.browser_dir

    def _find_python(self, runtime_dir: Path) -> str:
        cands = [
            runtime_dir / "venv" / "Scripts" / "python.exe",
            runtime_dir / ".venv" / "Scripts" / "python.exe",
            runtime_dir / "venv" / "bin" / "python",
            runtime_dir / "python_embeded" / "python.exe",
            runtime_dir / "Scripts" / "python.exe",
            runtime_dir / "python.exe",
        ]
        for c in cands:
            if c.exists() and c.is_file():
                return str(c.resolve())
        return ""

    def _has_playwright(self, py_exe: str) -> bool:
        if not py_exe:
            return False
        p = Path(py_exe)
        venv_root = p.parent.parent
        sp_win = venv_root / "Lib" / "site-packages" / "playwright"
        if sp_win.exists():
            return True
        if (venv_root / "lib").exists():
            for d in (venv_root / "lib").glob("python*/site-packages/playwright"):
                if d.exists():
                    return True
        return False

    def setup_runtime(self, packages: list[str] | None = None) -> dict[str, Any]:
        cfg = self.config.get()
        return self.installer.start_install(
            self._active_runtime_dir(cfg),
            packages=packages if packages is not None else ["playwright"],
        )

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        enabled = bool(cfg.get("web_enabled", False))
        mode = str(cfg.get("web_mode") or "auto").strip().lower()
        runtime_dir = self._active_runtime_dir(cfg)
        self.paths.browser_dir.mkdir(parents=True, exist_ok=True)
        py_exe = self._find_python(runtime_dir)
        pw_ready = self._has_playwright(py_exe)
        sys_browser = find_system_browser()

        if mode == "interactive":
            active_mode = "interactive"
            ready = bool(pw_ready)
        elif mode == "lightweight":
            active_mode = "lightweight"
            ready = True
        else:
            active_mode = "interactive" if pw_ready else "lightweight"
            ready = True

        setup_snap = self.installer.snapshot()
        with self._jobs_lock:
            is_busy = self._active_jobs > 0 or setup_snap.get("state") == "creating"

        return {
            "enabled": enabled,
            "busy": is_busy,
            "mode": mode,
            "active_mode": active_mode,
            "ready": ready,
            "interactive_ready": pw_ready,
            "playwright_ready": pw_ready,
            "python_path": py_exe,
            "system_browser": sys_browser,
            "cache_dir": str(self.paths.browser_dir),
            "runtime_dir": str(runtime_dir),
            "allow_local": bool(cfg.get("web_allow_local", False)),
            "headless": bool(cfg.get("web_headless", True)),
            "max_chars": int(cfg.get("web_max_chars") or 12000),
            "setup_runtime": setup_snap,
            "requirements": {
                "lightweight": {
                    "ok": True,
                    "label": "Built-in Web Search & Page Reader (HTTP + HTML parser)",
                },
                "interactive": {
                    "ok": bool(pw_ready),
                    "optional": mode != "interactive",
                    "label": "Interactive Browser Runtime (browser_runtime\\venv + playwright)",
                    "path": py_exe,
                },
                "system_browser": {
                    "ok": bool(sys_browser),
                    "optional": True,
                    "label": "Desktop Browser Engine (Edge / Chrome)",
                    "path": sys_browser,
                },
            },
        }

    def _parse_ddg_results(self, raw_html: str, limit: int) -> list[dict[str, str]]:
        doc = lxml_html.fromstring(raw_html)
        results: list[dict[str, str]] = []
        for block in doc.xpath("//div[contains(@class, 'result')]"):
            a_list = block.xpath(".//a[contains(@class, 'result__a')]")
            if not a_list:
                continue
            a_node = a_list[0]
            raw_href = str(a_node.get("href") or "").strip()
            clean_url = _clean_ddg_href(raw_href)
            if not clean_url.startswith(("http://", "https://")):
                continue
            title = re.sub(r"\s+", " ", "".join(a_node.itertext())).strip()
            snip_nodes = block.xpath(".//*[contains(@class, 'result__snippet')]")
            snippet = (
                re.sub(r"\s+", " ", "".join(snip_nodes[0].itertext())).strip()
                if snip_nodes
                else ""
            )
            results.append({"title": title, "url": clean_url, "snippet": snippet})
            if len(results) >= limit:
                break
        return results

    def _search_bing(self, query: str, limit: int) -> list[dict[str, str]]:
        resp = httpx.get(
            "https://www.bing.com/search",
            params={"q": query, "setlang": "en"},
            headers=_DEFAULT_HEADERS,
            timeout=15.0,
            follow_redirects=True,
        )
        resp.raise_for_status()
        doc = lxml_html.fromstring(resp.text)
        results: list[dict[str, str]] = []
        for block in doc.xpath("//li[contains(@class, 'b_algo')]"):
            a_list = block.xpath(".//h2//a[@href]")
            if not a_list:
                continue
            a_node = a_list[0]
            href = str(a_node.get("href") or "").strip()
            if not href.startswith(("http://", "https://")):
                continue
            title = re.sub(r"\s+", " ", "".join(a_node.itertext())).strip()
            snip_nodes = block.xpath(".//div[contains(@class, 'b_caption')]//p | .//p")
            snippet = (
                re.sub(r"\s+", " ", "".join(snip_nodes[0].itertext())).strip()
                if snip_nodes
                else ""
            )
            results.append({"title": title or href, "url": href, "snippet": snippet})
            if len(results) >= limit:
                break
        return results

    def _search_wikipedia(self, query: str, limit: int) -> list[dict[str, str]]:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": query,
                "limit": str(limit),
                "namespace": "0",
                "format": "json",
            },
            headers=_DEFAULT_HEADERS,
            timeout=12.0,
            follow_redirects=True,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or len(data) < 4:
            return []
        titles = data[1] or []
        descs = data[2] or []
        urls = data[3] or []
        results: list[dict[str, str]] = []
        for idx, u in enumerate(urls[:limit]):
            if not isinstance(u, str) or not u.startswith(("http://", "https://")):
                continue
            results.append(
                {
                    "title": str(titles[idx]) if idx < len(titles) else u,
                    "url": u,
                    "snippet": str(descs[idx]) if idx < len(descs) else "",
                }
            )
        return results

    def search(self, query: str, *, max_results: int = 6, cancel_check: Any = None) -> dict[str, Any]:
        clean_q = str(query or "").strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty.")
        limit = max(1, min(10, int(max_results or 6)))
        _ensure_system_truststore()
        with self._jobs_lock:
            self._active_jobs += 1
        try:
            def _do_search() -> dict[str, Any]:
                errors: list[str] = []
                # 1. Primary: DuckDuckGo HTML
                try:
                    r = httpx.post(
                        "https://html.duckduckgo.com/html/",
                        data={"q": clean_q, "kl": "wt-wt"},
                        headers=_DEFAULT_HEADERS,
                        timeout=14.0,
                        follow_redirects=True,
                    )
                    if r.status_code >= 400:
                        r = httpx.get(
                            "https://html.duckduckgo.com/html/",
                            params={"q": clean_q, "kl": "wt-wt"},
                            headers=_DEFAULT_HEADERS,
                            timeout=14.0,
                            follow_redirects=True,
                        )
                    r.raise_for_status()
                    ddg_rows = self._parse_ddg_results(r.text, limit)
                    if ddg_rows:
                        return {"query": clean_q, "count": len(ddg_rows), "results": ddg_rows, "engine": "duckduckgo"}
                except Exception as exc:
                    errors.append(f"duckduckgo: {exc}")

                # 2. Fallback: Bing Search (avoids ISP DNS/SSL block on duckduckgo.com)
                try:
                    bing_rows = self._search_bing(clean_q, limit)
                    if bing_rows:
                        return {"query": clean_q, "count": len(bing_rows), "results": bing_rows, "engine": "bing"}
                except Exception as exc:
                    errors.append(f"bing: {exc}")

                # 3. Fallback: Wikipedia OpenSearch API
                try:
                    wiki_rows = self._search_wikipedia(clean_q, limit)
                    if wiki_rows:
                        return {"query": clean_q, "count": len(wiki_rows), "results": wiki_rows, "engine": "wikipedia"}
                except Exception as exc:
                    errors.append(f"wikipedia: {exc}")

                if errors:
                    detail = errors[0]
                    if any("certificate_verify_failed" in e.lower() or "hostname mismatch" in e.lower() for e in errors):
                        detail = (
                            "Web search blocked or intercepted on this network (SSL Hostname mismatch). "
                            f"Tried DuckDuckGo, Bing & Wikipedia: {' | '.join(errors)[:280]}"
                        )
                    raise RuntimeError(detail)
                return {"query": clean_q, "count": 0, "results": []}

            return run_cancellable_call(_do_search, timeout_sec=32.0, cancel_check=cancel_check)
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def fetch_page(
        self,
        url: str,
        *,
        max_chars: int | None = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        cfg = self.config.get()
        allow_local = bool(cfg.get("web_allow_local", False))
        limit = max(1000, min(40000, int(max_chars or cfg.get("web_max_chars") or 12000)))
        safe_url = validate_public_url(url, allow_local=allow_local)
        _ensure_system_truststore()

        with self._jobs_lock:
            self._active_jobs += 1
        try:
            resp = run_cancellable_call(
                lambda: httpx.get(
                    safe_url,
                    headers=_DEFAULT_HEADERS,
                    timeout=25.0,
                    follow_redirects=True,
                ),
                timeout_sec=28.0,
                cancel_check=cancel_check,
            )
            final_url = str(resp.url)
            validate_public_url(final_url, allow_local=allow_local)
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "json" in ctype or "text/plain" in ctype or "markdown" in ctype or "xml" in ctype:
                raw_txt = resp.text.strip()
                return {
                    "url": final_url,
                    "status_code": resp.status_code,
                    "title": final_url,
                    "content": raw_txt[:limit],
                    "truncated": len(raw_txt) > limit,
                    "links": [],
                    "mode": "lightweight",
                }
            extracted = _extract_readable_html(resp.text, final_url, max_chars=limit)
            return {
                "url": final_url,
                "status_code": resp.status_code,
                "mode": "lightweight",
                **extracted,
            }
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def run_interactive(
        self,
        url: str,
        *,
        actions: list[dict[str, Any]] | None = None,
        headless: bool | None = None,
        capture_screenshot: bool = False,
        screenshot_path: Path | None = None,
        max_chars: int | None = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        cfg = self.config.get()
        st = self.status()
        py_exe = str(st.get("python_path") or "")
        if not py_exe or not st.get("playwright_ready"):
            raise RuntimeError(
                "Interactive Playwright runtime is not installed. Click 'Create Isolated Venv' in Plugins -> Web Browser "
                "or use lightweight web_read_page / web_search."
            )

        allow_local = bool(cfg.get("web_allow_local", False))
        safe_url = validate_public_url(url, allow_local=allow_local)
        limit = max(1000, min(40000, int(max_chars or cfg.get("web_max_chars") or 12000)))
        use_headless = bool(cfg.get("web_headless", True)) if headless is None else bool(headless)
        sys_browser = str(st.get("system_browser") or "")
        channel = ""
        if sys_browser:
            low = sys_browser.lower()
            if "msedge" in low:
                channel = "msedge"
            elif "chrome" in low:
                channel = "chrome"

        with self._jobs_lock:
            self._active_jobs += 1
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                spec_path = tmp_dir / "actions.json"
                shot_file = screenshot_path or (tmp_dir / "page.png")
                spec_path.write_text(
                    json.dumps(
                        {
                            "url": safe_url,
                            "actions": list(actions or []),
                            "headless": use_headless,
                            "channel": channel,
                            "capture_screenshot": bool(capture_screenshot),
                            "screenshot_path": str(shot_file),
                            "max_chars": limit,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                runner = tmp_dir / "run_pw.py"
                runner.write_text(
                    "import json, sys\n"
                    "from pathlib import Path\n"
                    "from playwright.sync_api import sync_playwright\n"
                    "spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                    "with sync_playwright() as p:\n"
                    "    launch_kw = {'headless': bool(spec.get('headless', True))}\n"
                    "    ch = spec.get('channel') or ''\n"
                    "    try:\n"
                    "        browser = p.chromium.launch(**launch_kw)\n"
                    "    except Exception:\n"
                    "        if ch:\n"
                    "            browser = p.chromium.launch(**launch_kw, channel=ch)\n"
                    "        else:\n"
                    "            raise\n"
                    "    page = browser.new_page()\n"
                    "    page.set_default_timeout(15000)\n"
                    "    page.goto(spec['url'], wait_until='domcontentloaded')\n"
                    "    page.wait_for_timeout(800)\n"
                    "    logs = []\n"
                    "    for act in spec.get('actions') or []:\n"
                    "        if not isinstance(act, dict): continue\n"
                    "        kind = str(act.get('type') or '').lower().strip()\n"
                    "        sel = str(act.get('selector') or '').strip()\n"
                    "        val = str(act.get('value') or '')\n"
                    "        if kind == 'goto' and val:\n"
                    "            page.goto(val, wait_until='domcontentloaded')\n"
                    "            logs.append(f'goto {val}')\n"
                    "        elif kind == 'click' and sel:\n"
                    "            page.locator(sel).first.click()\n"
                    "            logs.append(f'click {sel}')\n"
                    "        elif kind == 'fill' and sel:\n"
                    "            page.locator(sel).first.fill(val)\n"
                    "            logs.append(f'fill {sel}')\n"
                    "        elif kind == 'press' and sel:\n"
                    "            page.locator(sel).first.press(val or 'Enter')\n"
                    "            logs.append(f'press {sel}')\n"
                    "        elif kind == 'scroll':\n"
                    "            dy = int(act.get('y') or 600)\n"
                    "            page.mouse.wheel(0, dy)\n"
                    "            logs.append(f'scroll {dy}')\n"
                    "        elif kind == 'wait_ms':\n"
                    "            ms = max(100, min(10000, int(act.get('ms') or 1000)))\n"
                    "            page.wait_for_timeout(ms)\n"
                    "            logs.append(f'wait {ms}ms')\n"
                    "    page.wait_for_timeout(400)\n"
                    "    title = page.title()\n"
                    "    final_url = page.url\n"
                    "    text = page.evaluate('() => (document.body && document.body.innerText) || \"\"')\n"
                    "    links = page.evaluate('() => Array.from(document.querySelectorAll(\"a[href]\")).slice(0, 15).map(a => ({text: (a.innerText||\"\").trim().slice(0,120), url: a.href})).filter(x => x.url.startsWith(\"http\"))')\n"
                    "    shot_ok = False\n"
                    "    if spec.get('capture_screenshot') and spec.get('screenshot_path'):\n"
                    "        page.screenshot(path=spec['screenshot_path'], full_page=False)\n"
                    "        shot_ok = True\n"
                    "    browser.close()\n"
                    "max_c = int(spec.get('max_chars') or 12000)\n"
                    "print(json.dumps({'url': final_url, 'title': title, 'content': text[:max_c], 'truncated': len(text) > max_c, 'links': links, 'action_logs': logs, 'screenshot': spec['screenshot_path'] if shot_ok else ''}, ensure_ascii=False))\n",
                    encoding="utf-8",
                )
                proc = run_subprocess_cancellable(
                    [py_exe, str(runner), str(spec_path)],
                    timeout_sec=90.0,
                    cancel_check=cancel_check,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Playwright error: {(proc.stderr or proc.stdout)[:400]}")
                lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
                payload = {}
                for ln in reversed(lines):
                    if ln.startswith("{"):
                        payload = json.loads(ln)
                        break
                if not payload:
                    raise RuntimeError("Interactive browser returned empty output.")
                final_url = str(payload.get("url") or safe_url)
                validate_public_url(final_url, allow_local=allow_local)
                payload["mode"] = "interactive"
                if capture_screenshot and shot_file.exists():
                    payload["screenshot_bytes"] = shot_file.read_bytes()
                return payload
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def open_in_system_browser(self, url: str) -> dict[str, Any]:
        cfg = self.config.get()
        safe_url = validate_public_url(url, allow_local=bool(cfg.get("web_allow_local", False)))
        webbrowser.open(safe_url)
        return {"opened": True, "url": safe_url}
