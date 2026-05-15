from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import json
import os

import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI()

# Load catalog
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

catalog_path = os.path.join(BASE_DIR, "data", "catalog.json")

with open(catalog_path) as f:
    catalog = json.load(f)

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-1.5-flash")


# Request models
class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# Gemini response function
def generate_llm_reply(user_query, recommendations):

    try:

        prompt = f"""
        You are an SHL assessment recommendation assistant.

        RULES:
        - Recommend ONLY from provided assessments
        - Never invent assessments
        - Keep response concise

        User Query:
        {user_query}

        Matching Assessments:
        {recommendations}
        """

        response = model.generate_content(prompt)

        return response.text

    except Exception as e:

        print("Gemini Error:", e)

        return "Matching SHL assessments were found based on the provided hiring requirements."

# Chat endpoint
@app.post("/chat")
def chat(request: ChatRequest):

    # full conversation
    full_conversation = " ".join(
        [msg.content.lower() for msg in request.messages]
    )

    latest_message = request.messages[-1].content.lower()

    # blocked topics
    blocked_topics = [
        "salary",
        "legal",
        "lawsuit",
        "politics"
    ]

    for topic in blocked_topics:

        if topic in latest_message:

            return {
                "reply": "I only assist with SHL assessment recommendations.",
                "recommendations": [],
                "end_of_conversation": False
            }

    # comparison
    if "opq" in latest_message and "gsa" in latest_message:

        return {
            "reply": "OPQ32r measures personality and workplace behavior, while General Ability Screen measures reasoning and cognitive ability.",
            "recommendations": [],
            "end_of_conversation": False
        }

    # clarification
    if len(latest_message.split()) < 3:

        return {
            "reply": "Please specify the role or skills you are hiring for.",
            "recommendations": [],
            "end_of_conversation": False
        }

    matched_recommendations = []

    # catalog matching
    for item in catalog:

        for skill in item["skills"]:

            if skill in full_conversation:

                matched_recommendations.append({
                    "name": item["name"],
                    "url": item["url"],
                    "test_type": item["test_type"]
                })

                break

    # remove duplicates
    unique_recommendations = []

    seen = set()

    for rec in matched_recommendations:

        if rec["name"] not in seen:

            unique_recommendations.append(rec)

            seen.add(rec["name"])

    # recommendation response
    if unique_recommendations:

        llm_reply = generate_llm_reply(
            full_conversation,
            unique_recommendations
        )

        return {
            "reply": llm_reply,
            "recommendations": unique_recommendations[:10],
            "end_of_conversation": False
        }

    # fallback
    return {
        "reply": "Could you provide more hiring details?",
        "recommendations": [],
        "end_of_conversation": False
    }