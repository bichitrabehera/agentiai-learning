from openai import OpenAI  

client = OpenAI()  

response = client.responses.create( 
    model="anthropic.claude-haiku-5-5", 
    input=[ 
        {"role": "user", "content": "Write a one-sentence bedtime story about a unicorn."} 
    ] 
)  

print(response.output_text)