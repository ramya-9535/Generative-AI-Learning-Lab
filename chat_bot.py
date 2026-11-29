
from pyexpat.errors import messages

import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer

dotenv.load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")




class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages=[{"role": "system", "content": '''You are a helpful assistant. your name is Neon_bot.Introduce  yourself in the first message. give short and helpful answers'''}]
        self.total_tokens=0
        self.input_tokens=0
        self.output_tokens=0

        self.iteration=0

    def trim_messages(self,max_number=4):      
        if len(self.messages) < max_number:
            return
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        trimmed_messages = system_messages + other_messages[-max_number:]

        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration%5!=0:
            return
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages, last_messages = (other_messages[0:5], other_messages[5:10])
        response = self.llm.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    temperature=0.1,
                    messages=[{"role":'system','content':'summarize the following messages in a concise manner, keeping the key points and context intact. The summary should be brief and clear.'},
                               *early_messages],
                )
        summary_message ={
            'role': 'system', 'content': f'Summary of previous messages: {response.choices[0].message.content}'
        }

        self.messages = [*system_messages, summary_message, *last_messages]
        print('Summarization was successful.')
    
    def bot(self, message):
   
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True)

        response_text = ""
        for chunk in response:
            if chunk.choices[0]:
                delta=chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                  
            if chunk.usage:
                 self.total_tokens += chunk.usage.total_tokens
                 self.input_tokens += chunk.usage.prompt_tokens
                 self.output_tokens += chunk.usage.completion_tokens
        print()
        self.messages.append({"role": "assistant", "content": response_text})
        self.trim_messages()
        self.summarize_messages()
        
        return response_text
    
    def chat(self):
        encoding = encoding = tiktoken.get_encoding("cl100k_base")
        print("Welcome to the Chat Bot! Type 'q' to quit.")
        while True:
            self.iteration += 1
            user_input = input("You: ").strip().lower()
            if user_input == 'q':
                print('Good luck! See you next time.')
                break

            token_count= len(encoding.encode(user_input))
            print(token_count)

            if token_count>10:
                print("Your input is too long. Please enter a shorter message.")
                continue
            if self.total_tokens>10000:
                print("You have exceeded the maximum token limit. Please start a new session.")
                break
            
            self.bot(user_input)
           

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Total tokens used: {self.total_tokens}")
        print(f'${(self.input_tokens*0.05+self.output_tokens*0.08)/1_000_000:.2f}')
        

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

   

if __name__ == "__main__":
    main()
