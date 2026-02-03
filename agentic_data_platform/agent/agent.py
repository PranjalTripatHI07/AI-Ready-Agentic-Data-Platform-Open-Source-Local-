#!/usr/bin/env python3
"""
AI Agent for E-commerce Data Platform
Uses Ollama with Mistral model to answer natural language questions.
Executes SQL queries on Gold layer Delta tables.
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime

# LangChain imports
from langchain_community.llms import Ollama
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain.prompts import PromptTemplate
from langchain_community.utilities import SQLDatabase
from langchain.chains import LLMChain

# For reading Delta tables
import pandas as pd
import glob

# Configuration
OLLAMA_MODEL = "mistral"  # or "phi" for Phi-2
OLLAMA_BASE_URL = "http://localhost:11434"

import os as os_module
BASE_PATH = os_module.path.dirname(os_module.path.dirname(os_module.path.abspath(__file__)))

GOLD_PATHS = {
    "revenue_per_hour": os_module.path.join(BASE_PATH, "data/gold/revenue_per_hour"),
    "active_users_per_hour": os_module.path.join(BASE_PATH, "data/gold/active_users_per_hour"),
    "conversion_rate": os_module.path.join(BASE_PATH, "data/gold/conversion_rate")
}

FEATURES_PATH = os_module.path.join(BASE_PATH, "data/features/user_features")


class DataQueryEngine:
    """
    Engine for querying Delta Lake tables using pandas SQL.
    """
    
    def __init__(self):
        self.tables: Dict[str, pd.DataFrame] = {}
        self._load_tables()
    
    def _load_delta_table(self, path: str) -> Optional[pd.DataFrame]:
        """Load a Delta table as pandas DataFrame."""
        try:
            parquet_files = glob.glob(f"{path}/*.parquet")
            if parquet_files:
                df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
                return df
            else:
                print(f"No parquet files found in {path}")
                return None
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None
    
    def _load_tables(self):
        """Load all available tables."""
        print("Loading Gold layer tables...")
        
        for table_name, path in GOLD_PATHS.items():
            df = self._load_delta_table(path)
            if df is not None:
                self.tables[table_name] = df
                print(f"  ✓ Loaded {table_name}: {len(df)} rows")
        
        # Also load features table
        df = self._load_delta_table(FEATURES_PATH)
        if df is not None:
            self.tables["user_features"] = df
            print(f"  ✓ Loaded user_features: {len(df)} rows")
    
    def get_table_schemas(self) -> str:
        """Get schema information for all tables."""
        schemas = []
        for table_name, df in self.tables.items():
            columns = ", ".join([f"{col} ({df[col].dtype})" for col in df.columns])
            schemas.append(f"Table: {table_name}\n  Columns: {columns}\n  Rows: {len(df)}")
        return "\n\n".join(schemas)
    
    def execute_query(self, query: str) -> str:
        """
        Execute a pandas query on the available tables.
        Supports basic SQL-like operations.
        """
        try:
            # Parse and execute query
            query = query.strip()
            
            # Handle different query types
            if query.lower().startswith("select"):
                return self._execute_select(query)
            elif query.lower().startswith("describe") or query.lower().startswith("show"):
                return self.get_table_schemas()
            else:
                # Try to interpret as table exploration
                for table_name in self.tables:
                    if table_name.lower() in query.lower():
                        df = self.tables[table_name]
                        return f"Table {table_name}:\n{df.head(10).to_string()}"
                
                return f"Could not parse query. Available tables: {list(self.tables.keys())}"
        except Exception as e:
            return f"Query error: {str(e)}"
    
    def _execute_select(self, query: str) -> str:
        """Execute a SELECT-like query using pandas."""
        try:
            # Simple query parser
            import re
            
            # Extract table name from query
            from_match = re.search(r'from\s+(\w+)', query, re.IGNORECASE)
            if not from_match:
                return "Could not identify table in query"
            
            table_name = from_match.group(1)
            
            # Find matching table
            matched_table = None
            for t in self.tables:
                if t.lower() == table_name.lower() or table_name.lower() in t.lower():
                    matched_table = t
                    break
            
            if not matched_table:
                return f"Table '{table_name}' not found. Available: {list(self.tables.keys())}"
            
            df = self.tables[matched_table].copy()
            
            # Apply WHERE clause if present
            where_match = re.search(r'where\s+(.+?)(?:order|group|limit|$)', query, re.IGNORECASE)
            if where_match:
                # Simple condition parsing
                condition = where_match.group(1).strip()
                # Convert SQL operators to pandas
                condition = condition.replace("=", "==").replace("<>", "!=")
                try:
                    df = df.query(condition)
                except:
                    pass  # Skip if condition parsing fails
            
            # Apply ORDER BY if present
            order_match = re.search(r'order\s+by\s+(\w+)\s*(asc|desc)?', query, re.IGNORECASE)
            if order_match:
                col = order_match.group(1)
                ascending = order_match.group(2) is None or order_match.group(2).lower() == 'asc'
                if col in df.columns:
                    df = df.sort_values(col, ascending=ascending)
            
            # Apply LIMIT if present
            limit_match = re.search(r'limit\s+(\d+)', query, re.IGNORECASE)
            if limit_match:
                limit = int(limit_match.group(1))
                df = df.head(limit)
            else:
                df = df.head(10)  # Default limit
            
            return df.to_string()
        except Exception as e:
            return f"Query execution error: {str(e)}"
    
    def get_summary_stats(self, table_name: str) -> str:
        """Get summary statistics for a table."""
        if table_name not in self.tables:
            return f"Table '{table_name}' not found"
        
        df = self.tables[table_name]
        return f"Summary for {table_name}:\n{df.describe().to_string()}"


def create_sql_tool(query_engine: DataQueryEngine) -> Tool:
    """Create the SQL query tool for the agent."""
    return Tool(
        name="sql_query",
        func=query_engine.execute_query,
        description="""Execute SQL queries on the Gold layer tables.
Available tables:
- revenue_per_hour: hourly revenue aggregations (hour, total_revenue, purchase_count, avg_order_value)
- active_users_per_hour: hourly user activity (hour, active_users, total_events, unique_products_viewed)
- conversion_rate: conversion funnel metrics (hour, view_count, cart_count, purchase_count, conversion rates)
- user_features: user-level ML features

Use SQL-like queries, e.g., 'SELECT * FROM revenue_per_hour ORDER BY hour DESC LIMIT 5'"""
    )


def create_schema_tool(query_engine: DataQueryEngine) -> Tool:
    """Create tool to describe table schemas."""
    return Tool(
        name="describe_tables",
        func=lambda x: query_engine.get_table_schemas(),
        description="Get schema information for all available tables. Use when you need to know what data is available."
    )


def create_stats_tool(query_engine: DataQueryEngine) -> Tool:
    """Create tool to get summary statistics."""
    return Tool(
        name="table_stats",
        func=query_engine.get_summary_stats,
        description="Get summary statistics for a table. Input: table name (e.g., 'revenue_per_hour')"
    )


def create_agent():
    """Create the LangChain agent with Ollama LLM."""
    print("Initializing AI Agent...")
    
    # Initialize query engine
    query_engine = DataQueryEngine()
    
    # Initialize Ollama LLM
    try:
        llm = Ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1
        )
        print(f"✓ Connected to Ollama ({OLLAMA_MODEL})")
    except Exception as e:
        print(f"✗ Failed to connect to Ollama: {e}")
        print("Make sure Ollama is running: ollama serve")
        raise
    
    # Create tools
    tools = [
        create_sql_tool(query_engine),
        create_schema_tool(query_engine),
        create_stats_tool(query_engine)
    ]
    
    # Create prompt template
    template = """You are an AI data analyst for an e-commerce platform. 
You help users understand their business data by querying the Gold layer tables.

You have access to the following tools:
{tools}

Tool Names: {tool_names}

When answering questions:
1. First understand what data the user needs
2. Use describe_tables to see available data if needed
3. Use sql_query to fetch relevant data
4. Summarize the results in plain language
5. Provide actionable insights when possible

Use this format:

Question: the input question you must answer
Thought: think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate.from_template(template)
    
    # Create agent
    agent = create_react_agent(llm, tools, prompt)
    
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True
    )
    
    return agent_executor, query_engine


def run_interactive_session():
    """Run an interactive question-answering session."""
    print("=" * 60)
    print("E-commerce AI Data Agent")
    print("=" * 60)
    print("Ask questions about your e-commerce data in natural language.")
    print("Type 'quit' to exit.")
    print("=" * 60)
    
    try:
        agent, query_engine = create_agent()
    except Exception as e:
        print(f"\nFailed to initialize agent: {e}")
        print("\nFalling back to direct query mode...")
        query_engine = DataQueryEngine()
        agent = None
    
    print("\nExample questions:")
    print("  - What is the total revenue in the last hour?")
    print("  - Why did revenue drop in the last hour?")
    print("  - Which users are inactive?")
    print("  - Show me the conversion rates")
    print()
    
    while True:
        try:
            question = input("\n🤖 Ask a question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n" + "-" * 40)
            
            if agent:
                # Use the agent
                try:
                    response = agent.invoke({"input": question})
                    print("\n📊 Answer:")
                    print(response.get("output", "No response"))
                except Exception as e:
                    print(f"Agent error: {e}")
                    # Fallback to direct query
                    print("\nFalling back to direct query...")
                    result = query_engine.execute_query(question)
                    print(result)
            else:
                # Direct query mode
                result = query_engine.execute_query(question)
                print(result)
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    """Main entry point."""
    run_interactive_session()


if __name__ == "__main__":
    main()
