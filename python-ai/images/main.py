from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()


client = OpenAI()

result = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role" : "user",
            "content" : [
                {"type" : "text" , "text" : "generate a caption for this image in 50 words"},
                {"type" : "image_url" , "image_url" : {"url" : "https://images.unsplash.com/photo-1760301269447-fbc82b5a8d14?w=500&auto=format&fit=crop&q=60&ixlib=rb-4.1.0&ixid=NHwxMjA3fDA%3D"}}
            ]
        }
    ]
)

print(result.choices[0].message.content)