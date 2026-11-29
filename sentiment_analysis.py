
import dotenv
import os
from transformers import pipeline

from openai import OpenAI

dotenv.load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


class Analyzer:

    def __init__(self):

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing from .env file")

        self.classifier = pipeline(
                'zero-shot-classification',
                 model='typeform/distilbert-base-uncased-mnli'
            )
        self.system_message = {
            "role": "system",
            "content": "Classify the sentiment of the following text as positive, negative, or neutral. Return only the sentiment."
        }

    def sentiment_analysis(self, text):

        labels = ["finance", "health", "sports"]
        result = self.classifier(text, candidate_labels=labels)

        return result


def main():

    analyzer = Analyzer()

    result = analyzer.sentiment_analysis(
        "fitness activity is good for our body!"
    )

    print(result)


if __name__ == "__main__":
    main()
