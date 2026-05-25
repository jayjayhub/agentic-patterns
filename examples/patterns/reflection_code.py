from agentic_patterns.patterns.reflection_agent import execute_python
print("Code: 2^10")
output = execute_python.invoke({"code": "print(2 ** 10)"})
print(output)  # SUCCESS:\n1024
