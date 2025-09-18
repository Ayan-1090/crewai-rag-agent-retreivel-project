# crew_agent.py
from crewai import LLM, Agent, Task, Crew
from functional_files.rag_tool import rag_query_tool
from dotenv import load_dotenv
from crewai.process import Process
from crewai.project import CrewBase, agent, task, crew
from crewai_tools import SerperDevTool
from crewai import LLM
import os
import yaml

load_dotenv()


def load_yaml_config(path):  # Load YAML config files
    with open(path, "r") as f:
        return yaml.safe_load(f)


llm = LLM(
    model="gemini/gemini-2.0-flash-001",
    temperature=0.1,
    api_key=os.getenv("GEMINI_API_TOKEN"),
    project_id=os.getenv("GEMINI_PROJECT_ID")
)

os.environ["SERPER_API_KEY"] = os.getenv("SERPER_API_KEY")
# Initialize the tool for internet searching capabilities
google_search_tool = SerperDevTool(
    search_type="search"
)


@CrewBase
class hybridCrewTools:

    def __init__(self):
        self.agent_config = load_yaml_config("config/agents.yaml")
        self.tasks_config = load_yaml_config("config/tasks.yaml")

    @agent
    def hybrid_agent(self) -> Agent:
        return Agent(
            config=self.agent_config['Hybrid_QA_Assistant'],
            llm=llm,
            tools=[rag_query_tool, google_search_tool],
            verbose=True
        )

    @task
    def hybrid_task(self) -> Task:
        print(self.tasks_config['qa_task'])
        return Task(
            config=self.tasks_config['qa_task'],
            agent=self.hybrid_agent()
        )

    @crew
    def helper_crew(self) -> Crew:
        return Crew(
            agents=[self.hybrid_agent()],
            tasks=[self.hybrid_task()],
            process=Process.sequential
        )


if __name__ == "__main__":
    qa_helper = hybridCrewTools()
    # Example Query for RAG
    qa_helper.helper_crew().kickoff(inputs={
        "query": "What is the total revenue for the Q1 2025?"})
    # Example Query for Google Search
    qa_helper.helper_crew().kickoff(inputs={
        "query": "Future of AI in healthcare"})
