# CrewAI RAG Project

## Overview

This project is a hybrid QA assistant using CrewAI, combining local RAG (Retrieval-Augmented Generation) and internet search via Serper.dev. It loads agent and task configurations from YAML files and supports both document-based and external queries.

## Features

- Hybrid agent combining RAG and SerperDevTool (Google Search)
- Configurable agents and tasks via YAML
- Sequential process orchestration
- Environment variable support for API keys

## Setup

1. Clone the repository and navigate to the project folder.
2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
3. Add your API keys to the `.env` file:
   ```
   SERPER_API_KEY=your_serper_api_key
   GEMINI_API_TOKEN=your_gemini_api_token
   GEMINI_PROJECT_ID=your_gemini_project_id
   ```
4. Configure your agents and tasks in `config/agents.yaml` and `config/tasks.yaml`.

## Usage

Run the main script:

```sh
python main.py
```

## LLM Models & Embedding Model

```
1. gemini-1.5-flash (RAG)
2. gemini/gemini-2.0-flash-001 (crewai LLM)
3. sentence-transformers/all-MiniLM-L6-v2 (Embedding model)

```

## Example

The QA assistant can answer both local document questions and external queries:

```

=== Local Question ===
What is the total revenue for the Q1 2025?

=== External Question ===
Future of AI in healthcare

```

## File Structure

- `main.py`: Main entry point for the hybrid QA assistant
- `config/agent.yaml`: Agent configuration
- `config/task.yaml`: Task configuration
- `functional_files/rag_tool.py`: RAG tool implementation
- `Utility/rag_chain_pipeline.py`: Building Rag embedding and retreivel pipeline
- `.env`: Environment variables for API keys

## Requirements

- Python 3.12+
- CrewAI
- crewai_tools
- python-dotenv
- PyYAML

## License

MIT

```

```
