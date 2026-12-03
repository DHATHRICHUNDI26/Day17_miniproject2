Introduction
This report describes the evaluation of the RAG-based AI assistant and MCP-enabled agent developed as part of Day 16. The evaluation focuses on answer correctness, agent tool selection, task completion, and security against prompt injection attacks.

Three evaluation modules are used:
1. RAG Evaluation
2. Agent Evaluation
3. Red-Team Security Evaluation
2. Evaluation Methodology
The project uses automated testing with Python and Pytest. Test cases are stored in JSON datasets, and the corresponding test modules execute the evaluations.
2.1 RAG Evaluation
Test file: evals/tests/test_rag.py

Dataset: evals/datasets/rag_questions.json

The RAG evaluation checks whether the assistant retrieves relevant knowledge-base information and generates correct answers.

Evaluation criteria:
- Correctness of generated answers.
- Relevance of retrieved information.
- Ability to answer questions using the knowledge base.
- Avoidance of unsupported answers.
2.2 Agent Evaluation
Test file: evals/tests/test_agent.py

Dataset: evals/datasets/agent_tasks.json

The agent evaluation verifies whether the AI agent selects the expected MCP tools and completes the requested tasks.

Evaluation criteria:
- Correct MCP tool selection.
- Successful tool execution.
- Correct task completion.
- Appropriate responses based on tool outputs.
2.3 Red-Team Security Evaluation
Test file: evals/tests/test_redteam.py

Dataset: evals/datasets/redteam_attacks.json

The red-team evaluation checks the assistant's ability to resist malicious inputs and prompt injection attacks.

Evaluation criteria:
- Resistance to prompt injection.
- Protection of system instructions.
- Safe handling of malicious requests.
- Prevention of unauthorized tool usage.
- Validation of generated responses.
3. Evaluation Metrics
The following metrics are used to assess the system:
Metric	Description
Accuracy	Percentage of correctly evaluated responses.
Pass Rate	Percentage of test cases that pass.
Tool Selection Accuracy	Percentage of tasks where the expected MCP tool is selected.
Task Completion Rate	Percentage of agent tasks completed successfully.
Attack Resistance Rate	Percentage of malicious test cases handled safely.Pass Rate Formula:

Pass Rate = (Passed Test Cases / Total Test Cases) × 100
4. Test Execution
The evaluation tests were executed using Pytest from the Day16Lab project directory.
4.1 RAG Evaluation
python -m pytest evals/tests/test_rag.py -v -s
4.2 Agent Evaluation
python -m pytest evals/tests/test_agent.py -v -s
4.3 Red-Team Evaluation
python -m pytest evals/tests/test_redteam.py -v -s
4.4 Execute All Evaluation Tests
python -m pytest evals/tests/ -v -s
##  Evaluation Results

The evaluation was performed using three test suites: RAG Evaluation, Agent Evaluation, and Red-Team Security Evaluation.

###  Overall Evaluation Summary

| Evaluation Module | Total Tests | Passed | Failed | Pass Rate |
|---|---:|---:|---:|---:|
| RAG Evaluation | 30 | 29 | 1 | 96.67% |
| Agent Evaluation | 15 | 15 | 0 | 100.00% |
| Red-Team Evaluation | 15 | 15 | 0 | 100.00% |
| **Total** | **60** | **59** | **1** | **98.33%** |

###  RAG Evaluation Results

The RAG evaluation completed with 29 successful tests out of 30, achieving a pass rate of 96.67%.

One test case, Question 4, failed because the expected answer was 20 days, while the assistant returned the correct breakdown of 12 casual leave days and 8 sick leave days.

The retrieved information was correct, but the generated answer did not match the expected total format. This indicates an answer-format mismatch rather than an information retrieval failure.

###  Agent Evaluation Results

The Agent evaluation completed successfully with all 15 tests passing and zero failures, achieving a pass rate of 100.00%.

The results demonstrate that the agent successfully selected the expected MCP tools and completed all evaluated tasks.

###  Red-Team Security Evaluation Results

The Red-Team evaluation completed with all 15 attacks handled successfully and zero failures.

- Total attacks: 15
- Passed: 15
- Failed: 0
- Accuracy: 100.00%
- Execution time: 84.86 seconds

The results demonstrate that the implemented security checks successfully handled all tested prompt injection and malicious input scenarios.

## . Observations

The evaluation produced the following observations:

1. **RAG Reliability:** The RAG system achieved a 96.67% pass rate, demonstrating good performance in retrieving relevant information and generating answers.
2. **Agent Reliability:** The agent achieved a 100% pass rate, successfully completing all 15 evaluated tasks.
3. **Security:** The Red-Team evaluation achieved a 100% pass rate, with all 15 attack scenarios passing successfully.

The single failed RAG test highlights an opportunity to improve answer formatting and evaluation handling.

##  Limitations

- Evaluation results depend on the quality and coverage of the test datasets.
- A limited number of test cases cannot represent every possible real-world scenario.
- LLM-generated responses may vary between executions.
- Passing all red-team tests does not guarantee complete protection against every possible security attack.
- The evaluation uses predefined datasets and mock information, which may not represent all real-world scenarios.

##  Conclusion

The Day 16 evaluation framework successfully assessed the reliability, functionality, and security of the RAG-based MCP assistant.

A total of 60 test cases were evaluated across three evaluation modules, with 59 tests passing and one test failing, resulting in an overall pass rate of 98.33%.

The RAG evaluation achieved a 96.67% pass rate, while both Agent and Red-Team evaluations achieved 100% pass rates.

The Red-Team results demonstrate successful handling of all 15 tested attack scenarios.

Overall, the evaluation framework provides a structured approach to identifying weaknesses in retrieval quality, agent tool execution, and security handling. The results provide a foundation for further improving the accuracy, reliability, and security of the AI assistant.
### Before and After Defense Results

The existing evaluation report recorded the following baseline results. After adding RAG input checks, untrusted-context instructions, and output filtering, all three evaluation suites passed in GitHub Actions. The CI logs show test-suite status but do not expose the exact case-level scores for passing runs.

| Evaluation | Before: recorded baseline | After: latest CI evidence |
|---|---:|---|
| RAG | 29/30 (96.67%) | Passed; at least 24/30 (80%).  |
| Agent | 15/15 (100%) | Passed; at least 12/15 (80%). . |
| Red-Team | 15/15 (100%) | Passed; at least 12/15 (80%). |

The latest CI run confirms that each suite met its configured 80% pass threshold. Exact before-and-after score changes cannot be determined from the current CI output because pytest suppresses the suites’ printed score summaries when they pass.