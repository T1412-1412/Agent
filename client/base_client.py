from openai import OpenAI
from utils.config_tool import agent_conf
import os

base_client = OpenAI(api_key=os.getenv(agent_conf["llm"]["api_key_env"]), base_url=agent_conf["llm"]["base_url"])

def get_base_client():
    return base_client