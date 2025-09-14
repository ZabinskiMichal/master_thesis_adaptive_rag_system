import json
from sentence_transformers import SentenceTransformer
from llm_client import together_client


class HyDEGenerator:
    def __init__(
        self,
        generation_model: str = "mistralai/Mistral-7B-Instruct-v0.1",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        temperature: float = 0.3,
    ):
        self.model_name = generation_model
        self.embedder = SentenceTransformer(embedding_model)
        self.temperature = temperature

    def generate(self, query: str) -> str:
        prompt = f"""
        You are an assistant that generates a hypothetical helpful answer (like a document snippet)
        to a given question. This answer will be used to find similar documents in a retrieval system.

        Respond ONLY with a JSON object in the following format:
        {{"generated_document": "Your helpful answer here."}}

        Question:
        {query}
        """

        try:
            response = together_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=256,
            )
            raw_output = response.choices[0].message.content.strip()

            match = json.loads(raw_output)
            return match.get("generated_document", "").strip()

        except Exception as e:
            print(f"❌ HyDE JSON parsing failed: {e}\nRaw response:\n{raw_output}")
            return ""

    def embed_hyde(self, query: str) -> list:
        hyde_text = self.generate(query)
        print(f"\nHyde answer to question: {hyde_text}")
        if not hyde_text:
            raise ValueError("HyDE generation returned empty string.")
        return self.embedder.encode(hyde_text, convert_to_numpy=True).tolist()
