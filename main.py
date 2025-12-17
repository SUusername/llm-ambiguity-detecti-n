"""
Головний файл оркестрації та запуску системи.
"""
import torch
import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from config import AMBIGUITY_LEXICON, PROJECT_KNOWLEDGE_BASE, AMBIGUITY_TYPES
from agents import identifier_agent, classifier_agent
from utils import calculate_metrics

# --- Setup Data ---
# (Тут можна винести дані у окремий файл data/test_data.py, але для прикладу залишив тут)
TEST_REQUIREMENTS_TEXT = """
Система повинна забезпечувати швидкий доступ до всіх ресурсів. Користувачі зможуть змінювати дані. Нова функція "Звіти" може "виводити" результати за різними критеріями, але "виводити" може означати друк або відображення на екрані.
Доступ до системи буде "обмежений". Це може стосуватися кількості користувачів або часу доступу.
Інтерфейс користувача буде "інтуїтивно зрозумілим". Система повинна обробляти до 1000 запитів на секунду.
Модуль обробки платежів повинен підтримувати всі основні валюти.
Кнопка "Зберегти" буде доступна після редагування. Всі користувачі повинні мати доступ до цієї функції.
Користувач може видалити свій профіль. Функція пошуку дозволяє знаходити документи.
"Старі" дані будуть архівовані. Клієнти, які мають "VIP" статус, отримають пріоритетну підтримку.
"Дані" можуть бути пошкоджені, якщо сервер вимкнеться раптово. Це може призвести до "втрати" інформації.
"Програма" працює некоректно. Звіт має бути "повним" і містити всі необхідні поля.
"Система" повинна підтримувати одночасну роботу 100 користувачів.
"Функціональність" є ключовим аспектом.
"Користувачі" можуть використовувати систему з будь-якого пристрою. Завантаження файлів буде "швидким".
"Мобільний" додаток забезпечить доступ до основних функцій.
"Відгуки" користувачів будуть аналізуватися.
"""

GROUND_TRUTH = [
    {"text_fragment": "Нова функція \"Звіти\" може \"виводити\"...", "classification_type": "Lexical Ambiguity", "is_ambiguous": True},
    {"text_fragment": "Доступ до системи буде \"обмежений\".", "classification_type": "Referential Ambiguity", "is_ambiguous": True},
    # ... (додайте решту ground truth даних сюди)
]

def orchestrator(requirements_text, tokenizer, model):
    """
    Orchestrates the ambiguity detection pipeline.
    """
    print(">>> Phase 1: Identification...")
    identified = identifier_agent(
        requirements_text, tokenizer, model, 
        AMBIGUITY_LEXICON, PROJECT_KNOWLEDGE_BASE, confidence_threshold=0.5
    )
    
    if not identified:
        return []

    print(f">>> Phase 2: Classification ({len(identified)} fragments)...")
    final_results = []
    for item in identified:
        frag = item['text_fragment']
        cls_out = classifier_agent(frag, tokenizer, model, AMBIGUITY_TYPES, AMBIGUITY_LEXICON)
        
        final_results.append({
            "text_fragment": frag,
            "confidence_score": item['confidence_score'],
            "identifier_reasoning": item['reasoning'],
            "classification_analysis": cls_out['Analysis'],
            "classification_type": cls_out['Classification'],
            "classification_explanation": cls_out['Explanation']
        })
    return final_results

def main():
    print("Loading Model (flan-t5-large)...")
    tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-large')
    model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-large')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Model loaded on {device}")

    # Run Test
    print("\n--- Running Validation on Test Set ---")
    predictions = orchestrator(TEST_REQUIREMENTS_TEXT, tokenizer, model)
    metrics = calculate_metrics(predictions, GROUND_TRUTH)
    
    print("\n--- Metrics ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.2f}")

    # Interactive Loop
    while True:
        print("\nВведіть текст вимог (Enter двічі для запуску, Ctrl+C для виходу):")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if not line: break
            lines.append(line)
        
        user_text = "\n".join(lines)
        if not user_text.strip(): continue
        
        preds = orchestrator(user_text, tokenizer, model)
        print(json.dumps(preds, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()