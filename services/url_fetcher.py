"""
services/url_fetcher.py
========================
URL validation and article content retriever with Server-Side Request Forgery (SSRF) protection.
Prevents requests to internal, private, loopback, or non-HTTP endpoints.
"""

import re
import socket
import ipaddress
import urllib.parse
import requests
from bs4 import BeautifulSoup

_MAX_CONTENT_LENGTH = 1_000_000  # 1 MB max body size limit
_TIMEOUT_SECONDS = 5.0


def is_valid_url(text: str) -> bool:
    """Check if the string is a valid HTTP/HTTPS URL."""
    text_strip = text.strip()
    if not (text_strip.startswith('http://') or text_strip.startswith('https://')):
        return False
    parsed = urllib.parse.urlparse(text_strip)
    return bool(parsed.scheme in ('http', 'https') and parsed.netloc)


def is_safe_url(url: str) -> tuple[bool, str]:
    """
    Validates URL to prevent Server-Side Request Forgery (SSRF).
    Checks scheme and IP address ranges (blocks loopback, private, link-local, multicast).
    Returns (is_safe, error_message).
    """
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ('http', 'https'):
            return False, "Unsupported URL scheme. Only http and https are allowed."

        hostname = parsed.hostname
        if not hostname:
            return False, "Invalid URL hostname."

        # Block explicit localhost or local domain names
        if hostname.lower() in ('localhost', 'localhost.localdomain', '127.0.0.1', '::1', '0.0.0.0'):
            return False, "Access to localhost/internal addresses is strictly prohibited."

        # Resolve hostname to IP addresses
        addr_info = socket.getaddrinfo(hostname, None)
        for family, socktype, proto, canonname, sockaddr in addr_info:
            ip_str = sockaddr[0]
            ip_obj = ipaddress.ip_address(ip_str)

            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return False, f"Access to private/internal IP address ({ip_str}) is strictly prohibited."

        return True, ""
    except Exception as exc:
        return False, f"URL validation failed: {str(exc)}"


def fetch_url_content(url: str) -> dict:
    """
    Safely fetches and extracts text content from an article URL.
    Returns:
        {
            'success': bool,
            'title': str,
            'text': str,
            'url': str,
            'publisher': str,
            'error': str
        }
    """
    is_safe, err_msg = is_safe_url(url)
    if not is_safe:
        return {
            'success': False,
            'title': '',
            'text': '',
            'url': url,
            'publisher': '',
            'error': f"Security Warning: {err_msg}"
        }

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9'
    }

    try:
        resp = requests.get(url, headers=headers, timeout=_TIMEOUT_SECONDS, stream=True)
        if resp.status_code != 200:
            return {
                'success': False,
                'title': '',
                'text': '',
                'url': url,
                'publisher': '',
                'error': f"HTTP {resp.status_code} error when requesting URL."
            }

        content_type = resp.headers.get('Content-Type', '').lower()
        if 'text/html' not in content_type and 'xhtml' not in content_type:
            return {
                'success': False,
                'title': '',
                'text': '',
                'url': url,
                'publisher': '',
                'error': "URL does not point to an HTML web page."
            }

        # Read capped content body to prevent memory exhaustion attacks
        content_bytes = bytearray()
        for chunk in resp.iter_content(chunk_size=8192):
            content_bytes.extend(chunk)
            if len(content_bytes) > _MAX_CONTENT_LENGTH:
                break

        html_str = content_bytes.decode('utf-8', errors='ignore')
        soup = BeautifulSoup(html_str, 'html.parser')

        # Remove scripts, styles, nav, header, footer elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'form', 'iframe']):
            element.decompose()

        # Extract title
        title_tag = soup.find('title')
        title = title_tag.get_text().strip() if title_tag else ''
        if not title:
            h1 = soup.find('h1')
            title = h1.get_text().strip() if h1 else 'Retrieved Article'

        # Extract publisher domain / og:site_name
        publisher = ''
        og_site = soup.find('meta', property='og:site_name')
        if og_site and og_site.get('content'):
            publisher = og_site['content'].strip()
        else:
            publisher = urllib.parse.urlparse(url).netloc.replace('www.', '')

        # Extract main article paragraphs
        paragraphs = [p.get_text().strip() for p in soup.find_all('p') if len(p.get_text().strip().split()) >= 4]
        text_content = '\n\n'.join(paragraphs)

        if not text_content or len(text_content.split()) < 10:
            # Fallback to general body text
            body_text = soup.get_text(separator=' ', strip=True)
            text_content = ' '.join(body_text.split()[:500])

        if not text_content or len(text_content.split()) < 5:
            return {
                'success': False,
                'title': title,
                'text': '',
                'url': url,
                'publisher': publisher,
                'error': "Could not extract readable article text from the URL."
            }

        return {
            'success': True,
            'title': title,
            'text': f"{title}\n\n{text_content}",
            'url': url,
            'publisher': publisher,
            'error': ''
        }

    except requests.Timeout:
        return {
            'success': False,
            'title': '',
            'text': '',
            'url': url,
            'publisher': '',
            'error': "Request timed out while trying to reach the article URL."
        }
    except Exception as exc:
        return {
            'success': False,
            'title': '',
            'text': '',
            'url': url,
            'publisher': '',
            'error': f"Failed to retrieve article content: {str(exc)}"
        }
