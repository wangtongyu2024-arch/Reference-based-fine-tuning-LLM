"""
Example: Fine-tune Qwen with LoRA
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model_loader import load_finetuned_model, chat_with_model


def main():
    print("=" * 60)
    print("Fine-tuned Model Inference Example")
    print("=" * 60)
    
    # Load the fine-tuned model
    print("\nLoading fine-tuned model...")
    print("(This may take a few minutes on first run)")
    
    model, tokenizer = load_finetuned_model(
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        lora_path="fine_tuned_model"
    )
    
    print("\n" + "=" * 60)
    print("Chat with your fine-tuned model!")
    print("Type 'exit' to quit")
    print("=" * 60)
    
    # Chat loop
    while True:
        # Get user input
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        # Generate response
        print("Assistant: ", end="", flush=True)
        
        response = chat_with_model(
            model=model,
            tokenizer=tokenizer,
            question=user_input,
            system_prompt="You are a helpful academic assistant.",
            max_new_tokens=512,
            temperature=0.7
        )
        
        print(response)


if __name__ == "__main__":
    main()
