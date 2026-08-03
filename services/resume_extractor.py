import re

def clean_resume(text: str)-> str:
  text = re.sub(r"\n+","\n",text)
  text = re.sub(r"\s+"," ",text)
  return text
