
import re

def normalize_text(text):

    return re.sub(
        r"[^a-z0-9]",
        "",
        text.lower()
    )


def verify_name(extracted_text, entered_name):

    if not entered_name.strip():
        return "Please enter a name."

    document_text = normalize_text(extracted_text)
    expected_name = normalize_text(entered_name)

    if expected_name in document_text:
        return "Name Match"

    return "Name Not Matched"
