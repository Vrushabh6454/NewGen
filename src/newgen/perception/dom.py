from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.async_api import Page

logger = logging.getLogger(__name__)

class DOMPerception:
    """Extracts structural DOM representations (accessibility tree proxy) for perception."""
    
    async def extract_tree(self, page: Page) -> str:
        """Extract a simplified, semantic representation of the current page."""
        try:
            # We use a JS evaluation to extract a simplified representation of the interactive DOM
            script = """
            () => {
                function buildTree(node) {
                    if (node.nodeType === Node.TEXT_NODE) {
                        const text = node.textContent.trim();
                        return text ? { type: 'text', value: text } : null;
                    }
                    if (node.nodeType !== Node.ELEMENT_NODE) return null;
                    
                    const tag = node.tagName.toLowerCase();
                    // Ignore non-semantic tags for the summary
                    if (['script', 'style', 'noscript', 'meta', 'link'].includes(tag)) return null;
                    
                    const isInteractive = ['a', 'button', 'input', 'select', 'textarea'].includes(tag) 
                                          || node.onclick != null 
                                          || node.getAttribute('role') === 'button';
                                          
                    let children = [];
                    for (let child of node.childNodes) {
                        const childTree = buildTree(child);
                        if (childTree) children.push(childTree);
                    }
                    
                    if (children.length === 0 && !isInteractive && !node.textContent.trim()) {
                        return null; // Prune empty branches
                    }
                    
                    return {
                        tag: tag,
                        id: node.id || undefined,
                        class: node.className || undefined,
                        interactive: isInteractive || undefined,
                        href: node.href || undefined,
                        value: node.value || undefined,
                        children: children
                    };
                }
                return buildTree(document.body);
            }
            """
            tree = await page.evaluate(script)
            return self._format_tree(tree, 0)
        except Exception as e:
            logger.error("Failed to extract DOM tree: %s", e)
            return "Error extracting DOM tree."
            
    def _format_tree(self, node: Any, depth: int) -> str:
        if not node:
            return ""
            
        indent = "  " * depth
        if node.get("type") == "text":
            return f"{indent}{node.get('value')}\n"
            
        parts = [f"<{node.get('tag')}"]
        if node.get('id'): parts.append(f"id='{node.get('id')}'")
        if node.get('interactive'): parts.append("interactive")
        if node.get('href'): parts.append(f"href='{node.get('href')}'")
        
        opening = " ".join(parts) + ">"
        
        result = f"{indent}{opening}\n"
        for child in node.get("children", []):
            result += self._format_tree(child, depth + 1)
        return result
