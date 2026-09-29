import re
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)

@dataclass
class Fact:
    topic: str
    value: str

class FactExtractor:
    """Extracts explicit user facts from conversation turns using regex patterns.
    
    This avoids the cost and latency of making an LLM call for every turn,
    while reliably capturing common persistent facts.
    """
    
    def __init__(self):
        # List of (pattern, topic_group_index, value_group_index, static_topic)
        # If static_topic is None, it uses the captured group
        self.patterns = [
            # Name
            (r"(?:my\s+name\s+is|i\s+am|i'm|call\s+me)\s+([A-Z][a-zA-Z\s]+)", None, 1, "user_name"),
            # Age
            (r"(?:i\s+am|i'm)\s+(\d+)\s+(?:years?\s+old)", None, 1, "user_age"),
            # Pets
            (r"my\s+(dog|cat|pet|bird|fish)(?:'s\s+name|\s+is\s+named|\s+name\s+is)\s+([A-Z][a-zA-Z\s]+)", 1, 2, None),
            (r"i\s+have\s+a\s+(dog|cat|pet|bird|fish)\s+named\s+([A-Z][a-zA-Z\s]+)", 1, 2, None),
            # Location
            (r"(?:i\s+live\s+in|i\s+am\s+from|i'm\s+from)\s+([A-Z][a-zA-Z\s,]+)", None, 1, "location"),
            # Occupation
            (r"(?:i\s+work\s+as\s+a|i\s+am\s+a|i'm\s+a|i\s+work\s+at)\s+([A-Z][a-zA-Z\s]+)", None, 1, "occupation"),
            # Favorites
            (r"(?:my\s+favorite\s+|i\s+really\s+like\s+)(color|food|movie|book|game|song|band)\s+(?:is\s+)?([a-zA-Z\s]+)", 1, 2, None)
        ]
        
    def extract_facts(self, user_input: str, agent_response: str = "") -> List[Fact]:
        """Extract facts from the user input.
        
        Args:
            user_input: The text the user entered.
            agent_response: Optional context on how the agent replied.
            
        Returns:
            List of Fact objects found.
        """
        facts = []
        # Normalizing somewhat
        text = user_input.replace(".", "").replace(",", "").strip()
        
        for pattern, topic_idx, val_idx, static_topic in self.patterns:
            try:
                # We use IGNORECASE but many patterns require capital letters 
                # in the original text, so we'll actually use re.match with careful boundary checks
                # A simpler approach for regex is just searching the lowercased text
                # But names are often capitalized. Let's just do a case-insensitive search
                # on the whole text and let the regex group capture the exact casing.
                
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    topic = static_topic
                    if topic_idx is not None:
                        # Make topic nice (e.g. "favorite_color" or "pet_dog")
                        raw_topic = match.group(topic_idx).lower().strip()
                        if "favorite" in pattern or "like" in pattern:
                            topic = f"favorite_{raw_topic}"
                        elif "pet" in pattern or "dog" in pattern or "cat" in pattern:
                            topic = f"{raw_topic}_name"
                        else:
                            topic = raw_topic
                            
                    value = match.group(val_idx).strip()
                    if value and len(value) > 1:
                        facts.append(Fact(topic=topic, value=value))
                        logger.debug(f"Extracted fact: {topic} = {value}")
            except Exception as e:
                logger.debug(f"Fact extraction regex error on {pattern}: {e}")
                
        return facts
