import sys
import os
import json
import re
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm import LLMClient

class IntentCategory(str, Enum):
    ORDER_TRACKING = "Order/Tracking Status"
    CANCELLATION_REFUND = "Cancellation/Refund Request"
    ACCOUNT_AUTH = "Account Access/Authentication"
    BILLING_PAYMENT = "Billing/Payment Issue"
    SERVICE_OUTAGE = "Service Outage/Technical Bug"
    GENERAL_INQUIRY = "General Inquiry/Feedback"

class IntentClassificationResult(BaseModel):
    predicted_intent: IntentCategory = Field(description="Primary intent category for customer query.")
    secondary_intent: Optional[IntentCategory] = Field(default=None, description="Optional secondary intent category if query contains compound intents.")
    confidence_score: float = Field(description="Confidence level between 0.0 and 1.0.")
    reasoning: str = Field(description="Brief justification for chosen intent(s).")
    used_fallback: bool = Field(default=False, description="Whether regex fallback was used instead of strict JSON parsing.")
    raw_output: Optional[str] = Field(default=None, description="Raw LLM output for debugging/auditing.")

class IntentClassifier:
    def __init__(self, llm_client: LLMClient = None, generator_pipeline=None):
        if llm_client is not None:
            self.llm = llm_client
        else:
            self.llm = LLMClient.get_shared_client()

    def classify(self, customer_message: str) -> IntentClassificationResult:
        categories = [e.value for e in IntentCategory]
        schema_json = json.dumps(
            {
                "predicted_intent": "one of the 6 categories",
                "secondary_intent": "optional second category or null",
                "confidence_score": 0.9,
                "reasoning": "brief justification"
            },
            indent=2
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a customer intent classification system.\n"
                    f"Classify the input query into a primary intent (`predicted_intent`) and optionally a secondary intent (`secondary_intent`) from these exact categories: {categories}\n"
                    "Disambiguation rules:\n"
                    "- Use 'Cancellation/Refund Request' when the customer asks to cancel, return, or get a refund—even if they mention an order or package.\n"
                    "- Use 'Billing/Payment Issue' for double charges, declined cards, tax, or invoice errors.\n"
                    "- Use 'Account Access/Authentication' for login, password, locked account, or 2FA/OTP issues.\n"
                    "- Use 'Service Outage/Technical Bug' for app/website/device crashes, playback errors, or outages.\n"
                    "- Use 'Order/Tracking Status' only when the primary ask is shipping status, delivery ETA, or missing/delayed package tracking.\n"
                    "If the query contains compound/multiple distinct requests, emit `secondary_intent`; otherwise set `secondary_intent` to null.\n"
                    "Respond STRICTLY in JSON matching this structure:\n"
                    f"{schema_json}"
                )
            },
            {"role": "user", "content": f"Customer Message: '{customer_message}'"}
        ]

        raw_text = self.llm.chat_completion(messages, max_tokens=250, temperature=0.0, json_mode=True)
        cleaned_text = raw_text

        if "```json" in cleaned_text:
            cleaned_text = cleaned_text.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned_text:
            cleaned_text = cleaned_text.split("```")[1].split("```")[0].strip()

        # Regex fallback to isolate JSON object if surrounding commentary exists
        json_match = re.search(r'\{.*\}', cleaned_text, re.DOTALL)
        if json_match:
            cleaned_text = json_match.group(0)

        try:
            parsed_json = json.loads(cleaned_text)
            res = IntentClassificationResult(**parsed_json)
            res.raw_output = raw_text
            res.used_fallback = False
            return res
        except Exception:
            # Resilient fallback: first look specifically for predicted_intent value
            detected_intent = IntentCategory.GENERAL_INQUIRY
            pred_match = re.search(r'"?predicted_intent"?\s*:\s*"([^"]+)"', cleaned_text, re.IGNORECASE)
            if pred_match:
                pred_val = pred_match.group(1).strip().lower()
                for cat in IntentCategory:
                    if cat.value.lower() == pred_val or pred_val in cat.value.lower():
                        detected_intent = cat
                        break
            else:
                for cat in IntentCategory:
                    if cat.value.lower() in cleaned_text.lower():
                        detected_intent = cat
                        break

            # Try to extract confidence score
            conf_match = re.search(r'confidence_score"?\s*:\s*([0-9]*\.?[0-9]+)', cleaned_text)
            conf = float(conf_match.group(1)) if conf_match else 0.75

            return IntentClassificationResult(
                predicted_intent=detected_intent,
                confidence_score=min(max(conf, 0.0), 1.0),
                reasoning="Extracted via regex fallback after JSON parse failure.",
                used_fallback=True,
                raw_output=raw_text
            )