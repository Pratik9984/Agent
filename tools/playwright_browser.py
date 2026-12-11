import os
import asyncio

PLAYWRIGHT_WEB_ACTION_SCHEMA = {
    "name": "playwright_web_action",
    "description": "Perform advanced browser automation using Playwright (navigate, scrape text, click elements, fill input fields, or take full-page screenshots).",
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Target HTTP/HTTPS URL to navigate to.",
            },
            "action": {
                "type": "string",
                "enum": ["navigate", "scrape_text", "click", "type", "screenshot"],
                "description": "The browser action to execute. Defaults to 'navigate'.",
            },
            "selector": {
                "type": "string",
                "description": "CSS selector for click, type, or specific element scraping (e.g. 'button.submit', '#search-input').",
            },
            "text": {
                "type": "string",
                "description": "Text content to fill into input fields when action is 'type'.",
            }
        },
        "required": ["url"],
    },
}


def playwright_web_action(url: str, action: str = "navigate", selector: str = None, text: str = None) -> str:
    """Perform automated browser operations using Playwright.

    Args:
        url: Target URL.
        action: 'navigate', 'scrape_text', 'click', 'type', or 'screenshot'.
        selector: Optional CSS selector.
        text: Optional text to type.
    """
    url = url.strip()
    if not url.startswith("http://") and not url.startswith("https://"):
        url = f"https://{url}"
        
    action = action.lower().strip()
    
    try:
        from playwright.sync_api import sync_playwright
        from config import launch_playwright_browser

        with sync_playwright() as p:
            browser = launch_playwright_browser(p, headless=True)
            page = browser.new_page()
            page.goto(url, timeout=15000)
            
            result_msg = ""
            if action == "navigate":
                title = page.title()
                result_msg = f"Successfully navigated to '{url}'. Page Title: '{title}'"
            elif action == "scrape_text":
                if selector:
                    txt = page.locator(selector).inner_text()
                    result_msg = f"Scraped text from '{selector}':\n{txt}"
                else:
                    txt = page.inner_text("body")
                    clean_txt = "\n".join(line.strip() for line in txt.splitlines() if line.strip())
                    if len(clean_txt) > 2000:
                        clean_txt = clean_txt[:2000] + "..."
                    result_msg = f"Scraped webpage body text:\n{clean_txt}"
            elif action == "click":
                if not selector:
                    browser.close()
                    return "Error: CSS selector is required for click action."
                page.click(selector, timeout=5000)
                result_msg = f"Successfully clicked element matching selector '{selector}' on '{url}'."
            elif action == "type":
                if not selector or text is None:
                    browser.close()
                    return "Error: CSS selector and text content are required for type action."
                page.fill(selector, text, timeout=5000)
                result_msg = f"Successfully filled text into '{selector}' on '{url}'."
            elif action == "screenshot":
                path = os.path.join(os.getcwd(), "playwright_screenshot.png")
                page.screenshot(path=path, full_page=False)
                result_msg = f"Successfully saved webpage screenshot to '{path}'."
                
            browser.close()
            return result_msg
    except ImportError:
        # Fallback to standard urllib/BeautifulSoup scraping if playwright browsers are not initialized
        from tools.browser_automation import fetch_webpage_text
        return fetch_webpage_text(url)
    except Exception as e:
        return f"Playwright browser action error: {e}"
