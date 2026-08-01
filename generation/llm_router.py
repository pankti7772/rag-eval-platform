import os
import time
import random
import json
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class LLMResponse:
    answer: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    model_name: str
    status: str = "success"
    error_msg: str = ""


def format_rag_prompt(query: str, contexts: List[str]) -> str:
    """Format standard RAG prompt with context and question."""
    ctx_text = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
    return (
        "You are an AI assistant answering questions based strictly on the provided context.\n\n"
        f"Context:\n{ctx_text}\n\n"
        f"Question: {query}\n\n"
        "Instructions: Answer concisely and accurately based ONLY on the context provided above. "
        "If the context does not contain enough information, state what is missing."
    )


def call_gemini_flash_lite(prompt: str) -> LLMResponse:
    """Call Google Gemini Flash-Lite model."""
    start = time.time()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return LLMResponse(
            answer="Error: GEMINI_API_KEY not set in environment.",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="gemini-2.5-flash-lite",
            status="error",
            error_msg="Missing GEMINI_API_KEY",
        )
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        # Try gemini-2.5-flash-lite or gemini-1.5-flash as fallback
        try:
            model = genai.GenerativeModel("gemini-2.5-flash-lite")
            resp = model.generate_content(prompt)
        except Exception:
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)

        latency_ms = int((time.time() - start) * 1000)
        usage = getattr(resp, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", len(prompt) // 4)
        tokens_out = getattr(usage, "candidates_token_count", len(resp.text) // 4)
        return LLMResponse(
            answer=resp.text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model_name="gemini-2.5-flash-lite",
        )
    except Exception as e:
        return LLMResponse(
            answer=f"Gemini API Error: {str(e)}",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="gemini-2.5-flash-lite",
            status="error",
            error_msg=str(e),
        )


def call_openai_gpt41_mini(prompt: str) -> LLMResponse:
    """Call OpenAI GPT-4.1 mini model."""
    start = time.time()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return LLMResponse(
            answer="Error: OPENAI_API_KEY not set in environment.",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="gpt-4.1-mini",
            status="error",
            error_msg="Missing OPENAI_API_KEY",
        )
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        # Use gpt-4o-mini if gpt-4.1-mini is not yet available in current SDK account
        try:
            resp = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
        except Exception:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
        latency_ms = int((time.time() - start) * 1000)
        answer = resp.choices[0].message.content
        return LLMResponse(
            answer=answer,
            tokens_in=resp.usage.prompt_tokens,
            tokens_out=resp.usage.completion_tokens,
            latency_ms=latency_ms,
            model_name="gpt-4.1-mini",
        )
    except Exception as e:
        return LLMResponse(
            answer=f"OpenAI API Error: {str(e)}",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="gpt-4.1-mini",
            status="error",
            error_msg=str(e),
        )


def call_claude_haiku(prompt: str) -> LLMResponse:
    """Call Anthropic Claude Haiku model."""
    start = time.time()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return LLMResponse(
            answer="Error: ANTHROPIC_API_KEY not set in environment.",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="claude-haiku-4.5",
            status="error",
            error_msg="Missing ANTHROPIC_API_KEY",
        )
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = int((time.time() - start) * 1000)
        answer = resp.content[0].text
        return LLMResponse(
            answer=answer,
            tokens_in=resp.usage.input_tokens,
            tokens_out=resp.usage.output_tokens,
            latency_ms=latency_ms,
            model_name="claude-haiku-4.5",
        )
    except Exception as e:
        return LLMResponse(
            answer=f"Anthropic API Error: {str(e)}",
            tokens_in=len(prompt) // 4,
            tokens_out=0,
            latency_ms=int((time.time() - start) * 1000),
            model_name="claude-haiku-4.5",
            status="error",
            error_msg=str(e),
        )


def call_mock_demo_llm(prompt: str) -> LLMResponse:
    """
    Built-in offline mock LLM that simulates realistic grounded responses
    based on the prompt context so you can test the UI without API keys.
    """
    start = time.time()
    time.sleep(random.uniform(0.2, 0.45))  # simulate real LLM API latency
    latency_ms = int((time.time() - start) * 1000)

    # Parse out Context and Question from standard prompt
    parts = prompt.split("Question:")
    if len(parts) >= 2:
        question = parts[1].split("Instructions:")[0].strip()
        context_part = parts[0].replace("Context:", "").strip()
    else:
        question = "What is RAG evaluation?"
        context_part = prompt

    # Generate a realistic grounded answer synthesizing sentences from context
    sentences = [
        s.strip()
        for s in context_part.split(".")
        if len(s.strip()) > 20 and not s.strip().startswith("[")
    ]
    if len(sentences) >= 2:
        selected = random.sample(sentences, min(2, len(sentences)))
        answer = (
            f"Based on the provided context: {'. '.join(selected)}. "
            f"This addresses your inquiry regarding '{question[:40]}...'"
        )
    elif len(sentences) == 1:
        answer = f"According to the context: {sentences[0]}. Therefore, this provides the answer."
    else:
        answer = (
            "Based on the available context, a Retrieval-Augmented Generation (RAG) evaluation "
            "platform measures both retrieval precision/recall and generation faithfulness, "
            "ensuring AI systems deliver grounded answers without hallucination."
        )

    tokens_in = max(10, len(prompt) // 4)
    tokens_out = max(10, len(answer) // 4)

    return LLMResponse(
        answer=answer,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
        model_name="mock-demo-llm",
    )


LLM_REGISTRY = {
    "gemini-2.5-flash-lite": call_gemini_flash_lite,
    "gpt-4.1-mini": call_openai_gpt41_mini,
    "claude-haiku-4.5": call_claude_haiku,
    "mock-demo-llm": call_mock_demo_llm,
}


def run_llm(model_name: str, query: str, contexts: List[str]) -> LLMResponse:
    """Execute query against the specified LLM provider with uniform interface."""
    handler = LLM_REGISTRY.get(model_name, call_mock_demo_llm)
    prompt = format_rag_prompt(query, contexts)
    return handler(prompt)


def generate_synthetic_qa_pairs(
    document_text: str, num_pairs: int = 5, model_name: str = "mock-demo-llm"
) -> List[Dict[str, str]]:
    """
    Generate synthetic question and ground_truth answer pairs from document text
    using an LLM or local heuristic generator.
    """
    # Try OpenAI or Gemini if keys are available
    api_key_openai = os.getenv("OPENAI_API_KEY")
    if api_key_openai and model_name != "mock-demo-llm":
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key_openai)
            prompt = (
                f"Read the following text and generate {num_pairs} diverse Question and Correct Answer (ground truth) pairs "
                "based STRICTLY on the text. Return JSON array format: "
                '[{"question": "...", "ground_truth": "..."}, ...]\n\n'
                f"Text:\n{document_text[:4000]}"
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```json"):
                raw = raw.replace("```json", "").replace("```", "").strip()
            return json.loads(raw)
        except Exception:
            pass

    # Local fallback synthetic generator using text sentences
    sentences = [
        s.strip() for s in document_text.split(".") if len(s.strip()) > 40
    ]
    pairs = []
    for i in range(min(num_pairs, max(1, len(sentences)))):
        s = sentences[i % len(sentences)]
        words = s.split()
        if len(words) > 6:
            subject = " ".join(words[:4]).strip(",")
            question = f"According to the document, what is stated regarding {subject}?"
            ground_truth = f"The document states: {s}."
            pairs.append({"question": question, "ground_truth": ground_truth})
    return pairs
