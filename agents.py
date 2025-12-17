"""
Модуль реалізації агентів: RAG, Ідентифікатор та Класифікатор.
"""
import torch
import json
import re

def rag_component(text_fragment, llm_tokenizer, llm_model, ambiguity_lexicon, project_knowledge_base):
    """
    Performs Retrieval-Augmented Generation (RAG) to detect ambiguity.
    """
    ambiguity_terms_str = ", ".join(ambiguity_lexicon)
    
    prompt = f"""Analyze the following text for ambiguity based on the keywords and the provided project knowledge base. YOUR RESPONSE MUST BE A VALID JSON OBJECT ONLY. NO OTHER TEXT. DO NOT EXPLAIN. DO NOT INTRODUCE THE JSON.

    Text: "{text_fragment}"
    Ambiguity Keywords: {ambiguity_terms_str}
    Project Knowledge Base: {project_knowledge_base}

    The JSON object must have two keys: "confidence_score" (float between 0.0 and 1.0) and "reasoning" (string).
    If ambiguity is detected, 'confidence_score' should be > 0.0. The 'reasoning' should explain the ambiguity.
    If no ambiguity is detected, 'confidence_score' should be 0.0.

    Example JSON for ambiguity: {{"confidence_score": 0.85, "reasoning": "The term 'збій' is ambiguous..."}}
    Example JSON for no ambiguity: {{"confidence_score": 0.0, "reasoning": "No ambiguity found."}}

    Output JSON: {{
    """

    device = llm_model.device
    inputs = llm_tokenizer(prompt, return_tensors='pt', max_length=1024, truncation=True).to(device)

    try:
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=1024,
            num_beams=1,
            do_sample=False,
            early_stopping=True
        )
        generated_text = llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        cleaned_text = generated_text.strip()
        json_start = cleaned_text.find('{')
        json_end = cleaned_text.rfind('}')

        if json_start != -1 and json_end != -1 and json_start < json_end:
            json_string = cleaned_text[json_start : json_end + 1]
            response_json = json.loads(json_string)
        else:
            raise json.JSONDecodeError("No valid JSON", cleaned_text, 0)

        confidence_score = response_json.get('confidence_score', 0.0)
        reasoning = response_json.get('reasoning', 'Could not extract reasoning.')

        if not isinstance(confidence_score, (int, float)) or not (0.0 <= confidence_score <= 1.0):
            confidence_score = 0.0
            reasoning = "Invalid confidence score."

    except (json.JSONDecodeError, KeyError, Exception):
        # Fallback mechanism
        fallback_confidence = 0.0
        fallback_reasoning = "No ambiguity found based on fallback analysis."
        detected_keywords = [term for term in ambiguity_lexicon if term.lower() in text_fragment.lower()]

        if detected_keywords:
            fallback_confidence = 0.6
            fallback_reasoning = f"Fallback: keyword(s) '{', '.join(detected_keywords)}' found."

        confidence_score = fallback_confidence
        reasoning = fallback_reasoning

    return {"confidence_score": confidence_score, "reasoning": reasoning}

def identifier_agent(requirements_text, llm_tokenizer, llm_model, ambiguity_lexicon, project_knowledge_base, confidence_threshold=0.5):
    """
    Identifies potential ambiguities by splitting text and calling RAG component.
    """
    text_fragments = re.split(r'(?<=[.!?])\s+', requirements_text)
    text_fragments = [fragment.strip() for fragment in text_fragments if fragment.strip()]
    identified_ambiguities = []

    for fragment in text_fragments:
        rag_output = rag_component(fragment, llm_tokenizer, llm_model, ambiguity_lexicon, project_knowledge_base)
        confidence_score = rag_output.get('confidence_score', 0.0)
        
        if confidence_score >= confidence_threshold:
            identified_ambiguities.append({
                "text_fragment": fragment,
                "confidence_score": confidence_score,
                "reasoning": rag_output.get('reasoning')
            })

    return identified_ambiguities

def classifier_agent(text_fragment, llm_tokenizer, llm_model, ambiguity_types, ambiguity_lexicon):
    """
    Classifies the type of ambiguity using Chain-of-Thought.
    """
    ambiguity_types_str = ", ".join(ambiguity_types)
    prompt = f"""You are presented with a text fragment that has been identified as potentially ambiguous. Perform a Chain-of-Thought analysis.

1. Analysis (Аналіз): Explain why it is ambiguous.
2. Classification (Класифікація): Choose one type from: {ambiguity_types_str}.
3. Explanation (Пояснення): Concise explanation.

Text Fragment: "{text_fragment}"
Analysis:"""

    device = llm_model.device
    inputs = llm_tokenizer(prompt, return_tensors='pt', max_length=1024, truncation=True).to(device)
    
    final_analysis, final_classification, final_explanation = "", "", ""
    parsing_successful = False

    try:
        outputs = llm_model.generate(
            **inputs, max_new_tokens=512, num_beams=4, do_sample=True, temperature=0.7, early_stopping=True
        )
        generated_text = llm_tokenizer.decode(outputs[0], skip_special_tokens=True)

        analysis_match = re.search(r"Analysis\s*\(Аналіз\):\s*(.*?)(?=\nClassification|\nExplanation|$)", generated_text, re.DOTALL | re.IGNORECASE)
        classification_match = re.search(r"Classification\s*\(Класифікація\):\s*(.*?)(?=\nExplanation|$)", generated_text, re.DOTALL | re.IGNORECASE)
        explanation_match = re.search(r"Explanation\s*\(Пояснення\):\s*(.*?)$", generated_text, re.DOTALL | re.IGNORECASE)

        if analysis_match and classification_match and explanation_match:
            final_analysis = analysis_match.group(1).strip()
            final_classification = classification_match.group(1).strip()
            final_explanation = explanation_match.group(1).strip()
            parsing_successful = True
            
    except Exception as e:
        print(f"Error in classifier: {e}")

    if not parsing_successful:
        # Fallback logic based on keywords
        detected_keywords = [term for term in ambiguity_lexicon if term.lower() in text_fragment.lower()]
        if generated_text.strip() in ambiguity_types:
             final_classification = generated_text.strip()
             final_analysis = "Fallback: Direct classification from LLM."
        elif detected_keywords:
            if any(kw in detected_keywords for kw in ["обмежений", "всі користувачі"]): final_classification = "Referential Ambiguity"
            elif any(kw in detected_keywords for kw in ["інтуїтивно", "швидкий"]): final_classification = "Contextual Ambiguity"
            elif any(kw in detected_keywords for kw in ["всі основні"]): final_classification = "Scope Ambiguity"
            else: final_classification = "Lexical Ambiguity"
            final_analysis = f"Fallback: Keywords found: {detected_keywords}"
        else:
            final_classification = "No Ambiguity"

    return {
        "text_fragment": text_fragment,
        "Analysis": final_analysis,
        "Classification": final_classification,
        "Explanation": final_explanation
    }