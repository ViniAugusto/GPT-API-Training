import json
import os
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

system_prompt = "You are a helpful assistant. Answer the user's questions clearly and concisely."

history = [{"role": "system", "content": system_prompt}]



def get_weather(lat, lon):
    appKey = os.getenv("weather_api_key")

    url = f'http://api.weatherapi.com/v1/current.json?key={appKey}&q={lat},{lon}&aqi=no'

    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        location_name = data['location']['name']
        location_region = data['location']['region']
        location_country = data['location']['country']
        temperature = data['current']['temp_c']
        condition = data['current']['condition']['text']
        last_updated = data['current']['last_updated']
        feelslike_c = data['current']['feelslike_c']
        return {"temperature": temperature, "condition": condition, "last_updated": last_updated, "feelslike_c": feelslike_c, "location": {"location_name": location_name, "location_region": location_region, "location_country": location_country}}
    else:
        return f"Error: Unable to retrieve weather data for location. Please check the location and try again."


get_weather_tool = {
  "type": "function",
  "name": "get_weather",
  "description": "Retrieves current weather for the given location and the Local time when the real time data was updated.",
  "parameters": {
    "type": "object",
    "properties": {
      "lat": {
        "type": "string",
        "description": "Latitude of a city and country e.g. 48.8567"
      },
      "lon": {
              "type": "string",
              "description": "Longitude of a city and country e.g. 2.3522"
            }
    },
    "required": ["lat", "lon"],
    "additionalProperties": False
  },
  "strict": True
}



def chat_with_gpt(prompt):
    global history

    history.append({"role": "user", "content": prompt})

    response = client.responses.create(
        model="gpt-5.6",
        input=history,
        tools=[get_weather_tool],
    )

    for item in response.output:
        if item.type == "function_call":
            if item.name == "get_weather":
                history += response.output


                lat,lon = json.loads(item.arguments)["lat"], json.loads(item.arguments)["lon"]
                weather_info = get_weather(lat, lon)

                history.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": json.dumps(weather_info)
                })
                

                response = client.responses.create(
                    model="gpt-5.6",
                    tools=[get_weather_tool],
                    input=history,
                )
    history.append({"role": "assistant", "content": response.output_text})
    return response.output_text


if __name__ == "__main__":
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the chat. Goodbye!")
            break
        gpt_response = chat_with_gpt(user_input)
        print(f"GPT: {gpt_response}")