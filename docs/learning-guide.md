# Reading the application

Start with one support conversation. Ask for the price and stock of product 145, then ask “What is its price?” Read the files below in order. Keep the API response and the graph state side by side.

| Step | Read | Trace or change |
| --- | --- | --- |
| 1 | app/seed.py, app/store.py | Find product 145 and explain why its integer price becomes USD 24.90. Follow an order query until you see the customer filter. |
| 2 | app/main.py, app/service.py | Follow POST /api/v1/chat. Locate authentication, the request ID and the database row that owns the conversation. The HTTP middleware sets a correlation header and maps unexpected failures to a safe response. |
| 3 | app/provider.py | Inspect Plan. Compare the structured intent classification with the subsequent native tool request. Try a product search without an ID. |
| 4 | app/workflow.py | Follow classify → lookup → tools → answer. Look at the AIMessage.tool_calls and the ToolMessage produced by ToolNode. ToolRuntime supplies the authenticated customer for order_lookup. |
| 5 | State and Context in app/workflow.py | Follow selected_product_id across two turns. MessagesState has a reducer for messages. Selection fields use ordinary node updates. The provider and database stay in runtime context. |
| 6 | prepare and approval in app/workflow.py | Request cancellation for order 1001. Inspect the interrupt before approving. Follow Command(resume=...) from the API through to Store.submit. Look for the second eligibility check. |
| 7 | lifespan in app/main.py and tests/test_external.py | Find PostgresSaver.setup(). Read the reconnect test to see how a fresh graph resumes an existing interrupt. |
| 8 | app/rag.py and knowledge_base/ | Trace one warranty answer from Markdown section to embedding, ranked evidence, selected indices and displayed citation. |
| 9 | evaluation/run.py and its result files | Inspect one failed case. Decide whether intent, search arguments, retrieval, evidence selection or the expected answer explains the failure. |

A useful first extension is to add a second order-status question to the evaluation set using an unseen phrasing. Predict the route before running it. To study approval next, reject a return, repeat the same decision request and count the rows in order_requests.
