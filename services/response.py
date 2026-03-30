from typing import Dict, Optional

INTENT_RESPONSES = {
    "order_status": (
        "I can help with that. Please provide your order number, and I will check the latest status for you."
    ),
    "order_cancellation": (
        "I understand you want to cancel your order. I can start that process once you share the order ID."
    ),
    "refund_request": (
        "I can assist with the refund request. Please confirm the affected item or order reference."
    ),
    "subscription_issue": (
        "I see you have a subscription issue. Tell me whether it's billing, renewal, or access related."
    ),
    "technical_support": (
        "I can help with technical support. Describe the problem you are seeing, and I will guide you."
    ),
    "payment_issue": (
        "I can look into your payment issue. Please provide whether the charge was declined or duplicated."
    ),
    "shipping_question": (
        "I can check shipping details. Let me know the item and delivery address if available."
    ),
    "product_return": (
        "I can help you start a return. Please share your order number and the product you want to return."
    ),
    "account_update": (
        "I can update your account details. Tell me the field you want to change, like email or phone number."
    ),
    "general_inquiry": (
        "I am here to answer your customer support question. Please tell me how I may help."
    ),
    "uncertain": (
        "I didn't understand your request clearly. Could you please rephrase your question?"
    ),
    "unknown": (
        "I could not process that request. Please try again with a clearer question."
    ),
}


class ResponseService:
    def generate_response(self, intent: str, text: str, metadata: Optional[Dict] = None) -> str:
        template = INTENT_RESPONSES.get(intent, INTENT_RESPONSES["unknown"])
        if intent in INTENT_RESPONSES and intent not in {"unknown", "uncertain"}:
            return template
        if intent == "uncertain":
            return template
        return INTENT_RESPONSES["unknown"]
