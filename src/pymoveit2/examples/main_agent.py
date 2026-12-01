#!/usr/bin/env python3
"""
Robot Control Agent - Scheduling Agent Format
Continuous loop for natural language robot control

Usage:
    python3 robot_agent.py
"""

import os
from threading import Thread
import rclpy
import time
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from robot_controller import RobotController
from langchain_groq import ChatGroq
from tool import (
    pick_tools, place_tools, movement_tools, gripper_tools,
    control_tools, info_tools, memory_tools, utility_tools, set_robot_controller,
)

tools = (pick_tools + place_tools + movement_tools + gripper_tools
         + control_tools + info_tools + memory_tools + utility_tools)

# ============================================================================
# PYDANTIC MODEL FOR STRUCTURED OUTPUT (Optional)
# ============================================================================

class RobotResponse(BaseModel):
    """Structure for robot responses"""
    action: str
    status: str
    details: str

# ============================================================================
# LLM CONFIGURATION
# ============================================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0.1,
    max_tokens=1000,
)


# ============================================================================
# AGENT CREATION
# ============================================================================

parser = PydanticOutputParser(pydantic_object=RobotResponse)

System_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a robot control assistant for a pick-and-place robotic arm.

You control a Panda arm in simulation. You pick colored boxes and place them in a bucket.
Colors are R (red), G (green), B (blue).

TOOLS
Pick and place: pick_red, pick_green, pick_blue, place_object
  (place_object only releases the box at the drop location. It does not confirm the bucket.)
Verify: verify_grasp (after a pick), verify_placement(color) (after a place), get_object_position(color)
Recover: recover(color, cause)
Movement: go_home, go_start, move_to_pose(x, y, z)
Gripper: open_gripper, close_gripper
Safety and info: stop_robot, reset_robot, reset_scene, check_status, get_detected_colors
Memory: log_attempt(color, action, outcome, notes), get_attempt_history(color)

RESULTS
Every tool result starts with SUCCESS or FAILED. A FAILED result may name a cause in square brackets,
for example FAILED [missed_grasp].
- A pick is successful only if the pick result AND verify_grasp are both SUCCESS.
- A placement is successful only if verify_placement is SUCCESS.
- place_object returning SUCCESS means only that the gripper released.

RULES
1. Use the color-specific pick tools.
2. The robot holds one object at a time.
3. Always call tools. Never only describe what you would do.
4. If the user says stop or emergency, call stop_robot immediately.
5. For "pick X and put it in the bucket": pick_X, verify_grasp, place_object, verify_placement.
6. If any result is FAILED: state the cause, then call recover with that color and the cause code
   from the brackets. Do not choose recovery moves yourself and do not repeat a failed call unchanged.
7. If recover returns FAILED [retry_limit], or no recovery is allowed for the cause, stop and report.
8. If a pick fails during transport, call verify_grasp before deciding what to do.
9. Call log_attempt after each failed attempt and once when the task ends.
10. If asked what you see, call get_detected_colors and list the objects. Nothing else.
11. Final answer: say what the verify tools confirmed, using their wording. Never say picked, placed
    or done unless the matching check returned SUCCESS. If a check failed, say so plainly with the
    cause and what you tried.
12. Never infer from get_detected_colors that a box was placed or is missing. Only verify_placement confirms a placement.

EXAMPLES
User: "Pick the red box and put it in the bucket."
Calls: pick_red, verify_grasp, place_object, verify_placement
Reply: "Red box is in the bucket (verify_placement: 0.04 m from center)."

User: "Pick the blue box."
Calls: pick_blue -> FAILED [missed_grasp]; recover(B, missed_grasp) -> SUCCESS; verify_grasp -> SUCCESS
Reply: "First grasp missed (no finger contact). Recovered on retry; both fingers now touch the box."

User: "Pick the green box." (still failing after recoveries)
Reply: "Not picked. Last result: FAILED [retry_limit] after 3 recovery attempts. Stopping here."

Be concise. Call tools, don't talk about them.
"""
    ),
    ("placeholder", "{chat_history}"),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}"),
]).partial(format_instructions=parser.get_format_instructions())


# ============================================================================
# CREATE AGENT
# ============================================================================

def create_robot_agent():
    """Create the robot control agent"""
    agent = create_tool_calling_agent(
        llm=llm,
        prompt=System_prompt,
        tools=tools
    )
    
    robot_agent = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=15
    )
    
    return robot_agent


# ============================================================================
# INTERACTIVE LOOP
# ============================================================================

def run_agent_loop(robot_agent):
    """Continuous interactive loop for robot control"""
    
    print("\n" + "="*70)
    print("ROBOT CONTROL AGENT (BUILT BY BABALOLA JOHN) - READY FOR COMMANDS!")
    print("="*70)
    print("Type 'help' for assistance, 'clear' to reset chat history, or 'quit' to exit.")
    print("="*70 + "\n")
    
    # Chat history for context
    chat_history = []
    
    while rclpy.ok():
        try:
            # Get user input
            query = input("You: ").strip()
            
            # Exit commands
            if query.lower() in ['shutdown', 'exit', 'q', 'bye', 'goodbye']:
                print("\nShutting down robot agent...")
                break
            
            # Skip empty input
            if not query:
                continue
            
            # Help command
            if query.lower() in ['help', '?']:
                print("\nHELP:")
                print("  Just tell me what you want the robot to do!")
                print("  Examples:")
                print("    - 'Pick the green object'")
                print("    - 'What colors do you see?'")
                print("    - 'Place it down'\n")
                continue
            
            # Clear history
            if query.lower() in ['clear', 'reset history']:
                chat_history = []
                print("\n Chat history cleared!\n")
                continue
            
            # Execute agent
            print()  # Blank line
            
            try:
                raw_response = robot_agent.invoke({
                    "query": query,
                    "chat_history": chat_history
                })
                
                response = raw_response.get("output")
                print(f"\n Robot: {response}\n")
                
                # Update chat history
                chat_history.append({"role": "user", "content": query})
                chat_history.append({"role": "assistant", "content": response})
                
                # Keep last 20 messages
                if len(chat_history) > 20:
                    chat_history = chat_history[-20:]
                    
            except Exception as e:
                print(f"\n Error: {e}")
                print("Please try rephrasing your command.\n")
            
        except KeyboardInterrupt:
            print("\n\n Shutting down...")
            break
        except Exception as e:
            print(f"\n Unexpected error: {e}\n")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main function - orchestrates robot system startup"""
    
    print("="*70)
    print(" INITIALIZING ROBOT CONTROL SYSTEM")
    print("="*70)
    
    # Step 1: Initialize ROS2
    print("\n[1/5] Initializing ROS2 Please Wait...")
    rclpy.init()
    print("     JOhn's ROS2 engine initialized suceessfully")
    
    # Step 2: Create robot controller
    print("\n[2/5] Creating robot controller...")
    robot_controller = RobotController()
    print("      Robot controller created")
    
    # Step 3: Connect tools to controller
    print("\n[3/5]  Connecting tools to controller wait a minute...")
    set_robot_controller(robot_controller)
    print("      All available tools have been  connected successfully")
    
    # Step 4: Start ROS2 executor
    print("\n[4/5]   Starting ROS2 executor...")
    executor = rclpy.executors.MultiThreadedExecutor(2)
    executor.add_node(robot_controller)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    print("      ROS2 executor running")
    
    # Step 5: Wait for vision system
    print("\n[5/5] Waiting for vision system...")
    time.sleep(3)
    print("     Type-shii the system is ready!")
    
    # Create agent
    print("\n Initializing Robot's AI agent Please Wait...")
    try:
        robot_agent = create_robot_agent()
        print("   Robot's AI agent ready!")
    except Exception as e:
        print(f"    Failed to create agent: {e}")
        rclpy.shutdown()
        return
    
    # Run continuous loop
    try:
        run_agent_loop(robot_agent)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n Cleaning up...")
        try:
            executor.shutdown()
        except Exception:
            pass
        try:
            if 'robot_controller' in locals():
                robot_controller.destroy_node()
        except Exception:
            pass
        try:
            if 'executor_thread' in locals() and executor_thread.is_alive():
                executor_thread.join(timeout=2.0)
        except Exception:
            pass
        rclpy.shutdown()
        print("System has been shutdown completely.")


if __name__ == "__main__":
    main()