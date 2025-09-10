import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper

# Set page config for title and layout
st.set_page_config(page_title="NeuraAgent", layout="wide")

# Custom CSS for theme (inspired by neurabit.co; dark blue, white, and gray palette)
st.markdown("""
    <style>
    .main { background-color: #F7F9FB; }  /* Light gray background */
    .stButton>button { background-color: #2A4B7C; color: #FFFFFF; border-radius: 8px; }  /* Dark blue buttons */
    .stTextInput>div>div>input { background-color: #FFFFFF; color: #1A2A44; border: 1px solid #D3D8E0; }  /* White input, dark text */
    .stTextArea>div>textarea { background-color: #FFFFFF; color: #1A2A44; border: 1px solid #D3D8E0; }
    footer { visibility: hidden; }  /* Hide default Streamlit footer */
    .custom-footer { text-align: center; padding: 10px; color: #1A2A44; font-size: 14px; }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("NeuraAgent")

# Sidebar for API key input
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key to enable the agent.")

if not api_key:
    st.warning("Please enter your OpenAI API key in the sidebar to use the agent.")
else:
    try:
        # Initialize LLM
        llm = ChatOpenAI(openai_api_key=api_key, model="gpt-4o-mini", temperature=0)

        # Define tools for the agent
        search_tool = DuckDuckGoSearchRun(name="Web Search", description="Search the web for current information.")
        
        # Initialize Wikipedia API wrapper and tool
        wiki_api_wrapper = WikipediaAPIWrapper()
        wiki_tool = Tool(
            name="Wikipedia",
            func=wiki_api_wrapper.run,
            description="Look up facts and summaries from Wikipedia."
        )

        tools = [search_tool, wiki_tool]

        # Initialize the agent (ReAct style: Reasoning + Action)
        agent = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True
        )

        # Main UI
        st.header("neurabit's Agentic AI")
        st.markdown("""
        This demo showcases Agentic AI using LangChain. Enter a task below, and the agent will:
        - **Reason** step-by-step.
        - **Select and use tools** (e.g., web search or Wikipedia) autonomously.
        - **Act** to complete the task.
        
        Example tasks:
        - "What's the current weather in Paris? Then summarize the history of the Eiffel Tower."
        - "Plan a simple recipe for pasta and search for nutritional info."
        """)

        task = st.text_area("Enter a task for the agent:", height=100)

        if st.button("Run Agent"):
            if task:
                with st.spinner("Agent is thinking and acting..."):
                    try:
                        result = agent.run(task)
                        st.success("Task Complete!")
                        st.subheader("Agent Output:")
                        st.write(result)
                        
                        # Display agent reasoning (verbose output in console; summarized here)
                        with st.expander("View Agent Reasoning Steps"):
                            st.write("Check the terminal/console for detailed agent reasoning logs.")
                    except Exception as e:
                        st.error(f"Error during task execution: {str(e)}. Check your task or API limits.")
            else:
                st.warning("Please enter a task.")
    except Exception as e:
        st.error(f"Initialization error: {str(e)}. Ensure your API key is valid and dependencies are installed.")

# Custom footer
st.markdown('<div class="custom-footer">Copyright © 2025 | Powered by neurabit.co</div>', unsafe_allow_html=True)