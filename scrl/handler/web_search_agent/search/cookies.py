# =============================================================================
# Based on the open_deep_research example from the HuggingFace smolagents project.
#
# Original Authors: Aymeric Roucher, Albert Villanova del Moral, Thomas Wolf,
# Leandro von Werra, Erik Kaunismäki
#
# License: Apache 2.0
# Project URL: https://github.com/huggingface/smolagents
# =============================================================================


from requests.cookies import RequestsCookieJar


COOKIES_LIST = []

# Create a RequestsCookieJar instance
COOKIES = RequestsCookieJar()

# Add cookies to the jar
for cookie in COOKIES_LIST:
    COOKIES.set(cookie["name"], cookie["value"], domain=cookie["domain"], path=cookie["path"])
