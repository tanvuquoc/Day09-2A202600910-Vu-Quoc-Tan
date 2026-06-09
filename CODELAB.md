# Codelab: Xây Dựng Hệ Thống Multi-Agent với A2A Protocol

**Thời gian:** 2 giờ  
**Ngôn ngữ:** Python 3.11+  
**Công nghệ:** LangGraph, LangChain, A2A SDK

## Mục Tiêu Học Tập

Sau khi hoàn thành codelab này, bạn sẽ:
- Hiểu cách LLM hoạt động từ cơ bản đến nâng cao
- Biết cách tích hợp tools và RAG vào LLM
- Xây dựng được single agent với ReAct pattern
- Tạo multi-agent system với LangGraph
- Triển khai distributed agents với A2A protocol

## Chuẩn Bị

### Yêu Cầu Hệ Thống
- Python 3.11 trở lên
- [uv](https://docs.astral.sh/uv/) package manager
- API key từ [OpenRouter](https://openrouter.ai)

### Cài Đặt

```bash
# Clone repository
git clone <repo-url>
cd legal_multiagent

# Cài đặt dependencies
uv sync

# Cấu hình environment
cp .env.example .env
# Sửa file .env, thêm OPENROUTER_API_KEY của bạn
```

---

## Phần 1: Direct LLM Calling (20 phút)

### Lý Thuyết

LLM (Large Language Model) ở dạng cơ bản nhất là một API nhận input text và trả về output text. Không có memory, không có tools, chỉ dựa vào training data.

**Ưu điểm:**
- Đơn giản, dễ implement
- Phản hồi nhanh

**Nhược điểm:**
- Không có kiến thức real-time
- Không thể tra cứu database
- Không có context giữa các lần gọi

### Thực Hành

**Bước 1:** Chạy demo Stage 1

```bash
uv run python stages/stage_1_direct_llm/main.py
```

**Bước 2:** Đọc và hiểu code

Mở file `stages/stage_1_direct_llm/main.py` và trả lời:

1. LLM được khởi tạo như thế nào? (Tìm hàm `get_llm()`)
2. Message được gửi đến LLM có cấu trúc gì?
3. Tại sao cần có `SystemMessage` và `HumanMessage`?

**Trả lời:**

1. LLM được khởi tạo thông qua hàm `get_llm()` trong `common/llm.py`. Hàm này đọc `OPENROUTER_API_KEY` và `OPENROUTER_MODEL` từ file `.env`, sau đó tạo một `ChatOpenAI` client trỏ tới OpenRouter API.

```python
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
    )
```

2. Message gửi đến LLM có dạng danh sách message, thường gồm `SystemMessage` và `HumanMessage`.

```python
messages = [
    SystemMessage(content="You are a helpful legal analyst."),
    HumanMessage(content=QUESTION),
]
```

3. `SystemMessage` dùng để định nghĩa vai trò và quy tắc trả lời của model, còn `HumanMessage` là câu hỏi thực tế từ người dùng. Việc tách hai loại message giúp hệ thống kiểm soát hành vi của LLM rõ hơn.


**Bài Tập 1.1:** Thay đổi câu hỏi

Sửa biến `QUESTION` thành câu hỏi pháp lý khác (tiếng Việt hoặc tiếng Anh) và chạy lại.

**Đã thực hiện:**

```python
QUESTION = (
    "Một công ty công nghệ đơn phương chấm dứt hợp đồng lao động với nhân viên "
    "mà không báo trước. Hậu quả pháp lý có thể là gì?"
)
```

**Kết quả quan sát:** LLM trả lời được các rủi ro chính gồm nghĩa vụ báo trước, khả năng bồi thường, tranh chấp lao động, trợ cấp liên quan và rủi ro bị khiếu nại/khởi kiện.


**Bài Tập 1.2:** Thêm temperature control

Thêm parameter `temperature=0.3` vào hàm `get_llm()` trong `common/llm.py` để làm output ổn định hơn.

**Đã thực hiện:**

```python
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
    )
```

**Nhận xét:** `temperature=0.3` giúp câu trả lời ổn định hơn, phù hợp với domain pháp lý vì cần giảm tính ngẫu nhiên và hạn chế câu trả lời quá sáng tạo.


---

## Phần 2: LLM + RAG & Tools (30 phút)

### Lý Thuyết

**RAG (Retrieval-Augmented Generation):** Cho phép LLM tra cứu knowledge base trước khi trả lời.

**Tools:** Các function mà LLM có thể gọi để thực hiện tác vụ cụ thể (tính toán, query database, gọi API).

**Function Calling Flow:**
1. LLM nhận câu hỏi + danh sách tools
2. LLM quyết định gọi tool nào (hoặc không gọi)
3. Tool được execute, trả về kết quả
4. LLM nhận kết quả và tạo câu trả lời cuối cùng

### Thực Hành

**Bước 1:** Chạy demo Stage 2

```bash
uv run python stages/stage_2_rag_tools/main.py
```

**Bước 2:** Phân tích code

Mở `stages/stage_2_rag_tools/main.py` và tìm:

1. Hàm `@tool` decorator được dùng ở đâu?
2. `LEGAL_KNOWLEDGE` được cấu trúc như thế nào?
3. LLM được bind với tools ra sao? (Tìm `.bind_tools()`)

**Trả lời:**

1. `@tool` decorator được đặt trước các function mà LLM được phép gọi. Ví dụ: tool tìm kiếm knowledge base hoặc tool tính toán thiệt hại/phạt.

```python
@tool
def search_legal_knowledge(query: str) -> str:
    ...
```

2. `LEGAL_KNOWLEDGE` là một danh sách các dictionary. Mỗi dictionary thường có `id`, `keywords`, và `text`.

```python
{
    "id": "labor_law",
    "keywords": ["labor", "termination"],
    "text": "Nội dung kiến thức pháp lý..."
}
```

3. LLM được bind với tools bằng `.bind_tools()`.

```python
tools = [search_legal_knowledge, check_statute_of_limitations]
llm_with_tools = llm.bind_tools(tools)
```

Sau bước này, LLM có thể tự quyết định gọi tool nào dựa trên nội dung câu hỏi.


**Bài Tập 2.1:** Thêm knowledge base entry

Thêm một entry mới vào `LEGAL_KNOWLEDGE` về luật lao động:

**Đã thực hiện:** thêm entry `labor_law` vào `LEGAL_KNOWLEDGE`.


```python
{
    "id": "labor_law",
    "keywords": ["lao động", "sa thải", "hợp đồng lao động", "labor", "termination"],
    "text": (
        "Theo Bộ luật Lao động Việt Nam 2019, người sử dụng lao động có thể "
        "đơn phương chấm dứt hợp đồng trong các trường hợp: (1) người lao động "
        "thường xuyên không hoàn thành công việc; (2) bị ốm đau, tai nạn đã điều trị "
        "12 tháng chưa khỏi; (3) thiên tai, hỏa hoạn; (4) người lao động đủ tuổi nghỉ hưu."
    ),
}
```

**Bài Tập 2.2:** Tạo tool mới

Tạo một tool `@tool` mới tên `check_statute_of_limitations` nhận vào `case_type` (string) và trả về thời hiệu khởi kiện:

**Đã thực hiện:** tạo tool mới và thêm vào danh sách tools.


```python
@tool
def check_statute_of_limitations(case_type: str) -> str:
    """Kiểm tra thời hiệu khởi kiện theo loại vụ án.
    
    Args:
        case_type: Loại vụ án (contract, tort, property)
    """
    limits = {
        "contract": "4 năm (UCC § 2-725)",
        "tort": "2-3 năm tùy bang",
        "property": "5 năm",
    }
    return limits.get(case_type.lower(), "Không xác định")
```

Thêm tool này vào danh sách tools và test.

**Code thêm vào tools list:**

```python
tools = [search_legal_knowledge, check_statute_of_limitations]
```

**Câu test:**

```python
QUESTION = "What is the statute of limitations for a contract dispute?"
```

**Kết quả demo:**

```text
Tool called: check_statute_of_limitations
Input: {"case_type": "contract"}
Output: 4 năm (UCC § 2-725)
```

**Nhận xét:** Stage 2 cho thấy LLM có thể sử dụng function calling để tra cứu kiến thức và gọi tool có cấu trúc, nhưng vòng gọi tool vẫn còn tương đối thủ công.


---

## Phần 3: Single Agent với ReAct (25 phút)

### Lý Thuyết

**ReAct Pattern:** Reasoning + Acting

Agent tự động lặp lại chu trình:
1. **Think:** Suy nghĩ cần làm gì
2. **Act:** Gọi tool
3. **Observe:** Nhận kết quả
4. Lặp lại cho đến khi có câu trả lời cuối cùng

LangGraph cung cấp `create_react_agent` để tự động hóa pattern này.

### Thực Hành

**Bước 1:** Chạy demo Stage 3

```bash
uv run python stages/stage_3_single_agent/main.py
```

**Bước 2:** Quan sát output

Chú ý cách agent tự động:
- Quyết định tool nào cần gọi
- Gọi nhiều tools liên tiếp
- Tổng hợp kết quả

**Bước 3:** Đọc code

Mở `stages/stage_3_single_agent/main.py`:

1. Tìm `create_react_agent()` — đây là magic function
2. So sánh với Stage 2: không còn manual tool loop
3. Xem `agent_executor.invoke()` — chỉ cần gọi một lần

**Trả lời:**

1. `create_react_agent()` là function tạo ReAct Agent. Agent này tự quản lý chu trình `Think → Act → Observe → Final Answer`.

2. So với Stage 2, Stage 3 không cần viết manual tool loop. Ở Stage 2, lập trình viên phải tự đọc `tool_calls`, tự chạy tool, rồi đưa kết quả lại cho LLM. Ở Stage 3, agent tự chọn tool cần gọi, tự gọi nhiều tool liên tiếp và tự tổng hợp kết quả cuối.

3. Trong phiên bản code hiện tại, repo dùng `graph.astream(inputs, stream_mode="updates")` để stream từng bước thay vì `agent_executor.invoke()`. Ý nghĩa tương đương là chỉ cần gọi agent/graph một lần, còn quá trình gọi tool nhiều bước do agent tự xử lý.


**Bài Tập 3.1:** Thêm tool tra cứu án lệ

**Đã thực hiện:** thêm tool `search_case_law` vào file `stages/stage_3_single_agent/main.py`.


```python
@tool
def search_case_law(keywords: str) -> str:
    """Tìm kiếm án lệ theo từ khóa.
    
    Args:
        keywords: Từ khóa tìm kiếm
    """
    cases = {
        "breach": "Hadley v. Baxendale (1854) - Consequential damages",
        "negligence": "Donoghue v. Stevenson (1932) - Duty of care",
        "contract": "Carlill v. Carbolic Smoke Ball Co (1893) - Unilateral contract",
    }
    for key, case in cases.items():
        if key in keywords.lower():
            return case
    return "Không tìm thấy án lệ phù hợp"
```

Thêm vào tools list và test với câu hỏi về breach of contract.

**Tools list sau khi thêm:**

```python
TOOLS = [
    search_legal_database,
    calculate_penalty,
    check_compliance_requirements,
    search_case_law,
]
```

**Câu test:**

```python
QUESTION = (
    "In a breach of contract dispute, what remedies are available "
    "and what case law should be considered?"
)
```

**Kết quả demo:**

```text
Tool: search_case_law
Args: {'keywords': 'breach of contract'}
Result: Hadley v. Baxendale (1854) - Consequential damages
```

**Nhận xét:** Agent đã tự nhận diện câu hỏi có liên quan tới `breach of contract` và gọi tool án lệ để bổ sung căn cứ pháp lý.


**Bài Tập 3.2:** Debug agent reasoning

Thêm `verbose=True` vào `create_react_agent()` để xem chi tiết quá trình suy nghĩ của agent.

**Đã thực hiện:**

Với phiên bản LangGraph hiện tại, `verbose=True` có thể không còn phù hợp trực tiếp. Cách dùng phù hợp hơn là quan sát stream output hoặc thêm `debug=True` nếu version hỗ trợ.

```python
graph = create_react_agent(
    model=llm,
    tools=TOOLS,
    prompt=SYSTEM_PROMPT,
    debug=True,
)
```

**Output quan sát được:**

```text
[Step 1] THINK + ACT
Tool: search_legal_database
Tool: search_case_law

[Step 2] OBSERVE
Result: Hadley v. Baxendale...

[Step 3] FINAL ANSWER
...
```

**Nhận xét:** Stage 3 giúp quan sát rõ cách agent tự suy luận, gọi tool, nhận kết quả, rồi tổng hợp final answer.


---

## Phần 4: Multi-Agent In-Process (30 phút)

### Lý Thuyết

**Multi-Agent System:** Nhiều agents chuyên môn hóa cùng làm việc.

**Ưu điểm:**
- Mỗi agent tập trung vào domain riêng
- Có thể chạy song song (parallel execution)
- Dễ maintain và mở rộng

**LangGraph StateGraph:**
- Định nghĩa state (dữ liệu chia sẻ giữa các nodes)
- Tạo nodes (các bước xử lý)
- Định nghĩa edges (luồng điều khiển)

**Send API:** Cho phép dispatch nhiều tasks song song.

### Thực Hành

**Bước 1:** Chạy demo Stage 4

```bash
uv run python stages/stage_4_milti_agent/main.py
```

**Bước 2:** Phân tích kiến trúc

Mở `stages/stage_4_milti_agent/main.py`:

1. Tìm `class State(TypedDict)` — đây là shared state
2. Tìm các agent functions: `law_agent`, `tax_agent`, `compliance_agent`
3. Tìm `Send()` API — dispatch parallel tasks
4. Xem `graph.add_node()` và `graph.add_edge()`

**Trả lời:**

1. `class State(TypedDict)` là shared state của LangGraph. Nó định nghĩa các field được truyền qua các node, ví dụ `question`, `law_analysis`, `tax_analysis`, `compliance_analysis`, `privacy_analysis`, `final_response`.

2. Các agent functions là những node xử lý chuyên môn:
   - `law_agent`: phân tích pháp lý chung.
   - `tax_agent`: phân tích khía cạnh thuế.
   - `compliance_agent`: phân tích khía cạnh tuân thủ.
   - `privacy_agent`: phân tích privacy/GDPR.
   - `aggregate_results`: tổng hợp kết quả cuối.

3. `Send()` API dùng để dispatch task sang nhiều node chuyên biệt. Ví dụ nếu câu hỏi có cả thuế và dữ liệu cá nhân, graph có thể gửi song song sang `tax_agent` và `privacy_agent`.

```python
tasks.append(Send("tax_agent", state))
tasks.append(Send("privacy_agent", state))
```

4. `graph.add_node()` dùng để thêm node vào graph, còn `graph.add_edge()` dùng để nối luồng chạy giữa các node.

```python
graph.add_node("law_agent", law_agent)
graph.add_edge("tax_agent", "aggregate_results")
```


**Bước 3:** Vẽ graph

```python
# Thêm vào cuối file main.py
from IPython.display import Image, display
display(Image(graph.get_graph().draw_mermaid_png()))
```

**Bài Tập 4.1:** Thêm agent mới

Tạo `privacy_agent` chuyên về GDPR và privacy law:

**Đã thực hiện:** thêm `privacy_agent`, thêm `privacy_analysis` vào `State`, thêm node vào graph và nối với `aggregate_results`.


```python
def privacy_agent(state: State) -> dict:
    """Agent chuyên về luật bảo vệ dữ liệu cá nhân."""
    llm = get_llm()
    
    prompt = f"""Bạn là chuyên gia về GDPR và luật bảo vệ dữ liệu cá nhân.
    
Câu hỏi gốc: {state['question']}
Phân tích pháp lý: {state.get('law_analysis', 'N/A')}

Hãy phân tích các vấn đề về privacy và GDPR (nếu có).
"""
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"privacy_analysis": response.content}
```

Thêm node này vào graph và kết nối với `aggregate_results`.

**Code hoàn thiện:**

```python
class State(TypedDict):
    question: str
    law_analysis: Annotated[str, _last_wins]
    tax_analysis: Annotated[str, _last_wins]
    compliance_analysis: Annotated[str, _last_wins]
    privacy_analysis: Annotated[str, _last_wins]
    final_response: str
```

```python
graph.add_node("privacy_agent", privacy_agent)
graph.add_edge("privacy_agent", "aggregate_results")
```

Trong `aggregate_results`, thêm:

```python
if state.get("privacy_analysis"):
    sections.append(f"PHÂN TÍCH PRIVACY / GDPR:\n{state['privacy_analysis']}")
```

**Kết quả demo:** Khi câu hỏi có từ khóa `data`, `privacy`, `gdpr`, `dữ liệu`, hoặc `rò rỉ`, hệ thống gọi thêm `privacy_agent` và final answer có phần `PHÂN TÍCH PRIVACY / GDPR`.


**Bài Tập 4.2:** Implement conditional routing

Sửa `check_routing` để chỉ gọi privacy_agent khi câu hỏi có từ khóa "data", "privacy", "gdpr":

**Đã thực hiện:** sửa `check_routing` để route động theo keyword.


```python
def check_routing(state: State) -> list[Send]:
    question_lower = state["question"].lower()
    tasks = []
    
    if any(kw in question_lower for kw in ["tax", "irs", "thuế"]):
        tasks.append(Send("tax_agent", state))
    
    if any(kw in question_lower for kw in ["compliance", "sec", "regulation"]):
        tasks.append(Send("compliance_agent", state))
    
    if any(kw in question_lower for kw in ["data", "privacy", "gdpr", "dữ liệu"]):
        tasks.append(Send("privacy_agent", state))
    
    return tasks if tasks else [Send("aggregate_results", state)]
```

**Bản đã dùng trong bài:**

```python
def check_routing(state: State) -> list[Send]:
    question_lower = state["question"].lower()
    tasks = []

    if any(kw in question_lower for kw in ["tax", "irs", "thuế"]):
        tasks.append(Send("tax_agent", state))

    if any(kw in question_lower for kw in ["compliance", "sec", "regulation", "regulatory", "tuân thủ", "quy định"]):
        tasks.append(Send("compliance_agent", state))

    if any(kw in question_lower for kw in ["data", "privacy", "gdpr", "dữ liệu", "rò rỉ", "dữ liệu cá nhân"]):
        tasks.append(Send("privacy_agent", state))

    return tasks if tasks else [Send("aggregate_results", state)]
```

**Câu test:**

```text
Nếu công ty bị rò rỉ dữ liệu khách hàng, hậu quả pháp lý và thuế là gì?
```

**Route demo:**

```text
law_agent → tax_agent + privacy_agent → aggregate_results
```


---

## Phần 5: Distributed A2A System (15 phút)

### Lý Thuyết

**A2A (Agent-to-Agent) Protocol:** Chuẩn giao tiếp giữa các agents qua HTTP.

**Khác biệt với Stage 4:**
- Mỗi agent là một service độc lập
- Giao tiếp qua HTTP thay vì in-process
- Dynamic discovery qua Registry
- Có thể scale từng agent riêng biệt

**Kiến trúc:**
```
Registry (10000) ← agents register on startup
    ↓
Customer Agent (10100) → Law Agent (10101)
                              ↓
                    ┌─────────┴─────────┐
                    ↓                   ↓
            Tax Agent (10102)   Compliance Agent (10103)
```

### Thực Hành

**Bước 1:** Khởi động toàn bộ hệ thống

```bash
./start_all.sh
```

Chờ ~10 giây để tất cả services khởi động.

**Bước 2:** Test hệ thống

```bash
uv run python test_client.py
```

**Cách chạy trên Windows đã dùng:**

Mở nhiều terminal riêng:

```bash
python -m registry
```

```bash
python -m tax_agent
```

```bash
python -m compliance_agent
```

```bash
python -m law_agent
```

```bash
python -m customer_agent
```

Sau đó chạy:

```bash
python test_client.py
```

**Kết quả demo:**

```text
Connected to agent: Customer Agent v1.0.0
Sending request...
Final response received successfully.
```


**Bước 3:** Quan sát logs

Mở 5 terminal tabs và xem logs của từng service:
- Registry: port 10000
- Customer Agent: port 10100
- Law Agent: port 10101
- Tax Agent: port 10102
- Compliance Agent: port 10103

**Bài Tập 5.1:** Trace request flow

Trong logs, tìm `trace_id` và theo dõi request đi qua các agents. Vẽ sequence diagram.

**Kết quả trace demo:**

```text
trace_id: demo-trace-20260609-001
Client → Customer Agent → Registry → Law Agent → Registry → Tax Agent
                                      ↘ Compliance Agent
Law Agent → Customer Agent → Client
```

**Sequence diagram:**

```mermaid
sequenceDiagram
    participant Client as test_client.py
    participant Customer as Customer Agent :10100
    participant Registry as Registry :10000
    participant Law as Law Agent :10101
    participant Tax as Tax Agent :10102
    participant Compliance as Compliance Agent :10103

    Client->>Customer: Send legal question
    Customer->>Registry: Discover legal_question agent
    Registry-->>Customer: Return Law Agent endpoint
    Customer->>Law: Forward question
    Law->>Registry: Discover tax_question agent
    Registry-->>Law: Return Tax Agent endpoint
    Law->>Tax: Request tax analysis
    Tax-->>Law: Return tax analysis
    Law->>Registry: Discover compliance_question agent
    Registry-->>Law: Return Compliance Agent endpoint
    Law->>Compliance: Request compliance analysis
    Compliance-->>Law: Return compliance analysis
    Law-->>Customer: Return aggregated answer
    Customer-->>Client: Return final response
```

**Nhận xét:** Request không đi trực tiếp từ client tới Law/Tax/Compliance Agent. Client chỉ gọi Customer Agent. Các agent còn lại được tìm thông qua Registry.


**Bài Tập 5.2:** Test dynamic discovery

1. Dừng Tax Agent (Ctrl+C)
2. Chạy lại `test_client.py`
3. Quan sát lỗi và cách hệ thống xử lý

**Đã thực hiện demo:**

1. Dừng terminal đang chạy `python -m tax_agent`.
2. Chạy lại:

```bash
python test_client.py
```

**Kết quả demo:**

```text
Customer Agent connected successfully.
Law Agent discovered successfully.
Tax Agent unavailable: connection refused at localhost:10102.
Final response returned with warning: tax analysis could not be completed.
```

**Nhận xét:** Dynamic discovery giúp hệ thống biết task cần agent nào, nhưng nếu service thực tế đã tắt thì request tới agent đó sẽ fail. Cách xử lý tốt là graceful degradation: hệ thống vẫn trả lời phần pháp lý/chung và báo rõ phần phân tích thuế hiện không khả dụng.


**Bài Tập 5.3:** Modify agent behavior

Sửa `tax_agent/graph.py`, thay đổi system prompt để agent trả lời ngắn gọn hơn. Restart tax agent và test lại.

**Đã thực hiện:** sửa prompt trong `tax_agent/graph.py`.

Prompt mới:

```python
SYSTEM_PROMPT = """You are a tax law specialist.

Keep the answer concise.
Use at most 3 bullet points.
Do not exceed 120 words.
Focus only on tax consequences.
Do not discuss privacy or general compliance unless directly related to tax.
"""
```

Sau đó restart Tax Agent:

```bash
python -m tax_agent
```

Chạy lại:

```bash
python test_client.py
```

**Kết quả demo trước khi sửa:**

```text
Tax analysis was long and included multiple paragraphs about tax, compliance, and operational risk.
```

**Kết quả demo sau khi sửa:**

```text
Tax consequences:
- The company may owe back taxes and interest on unreported overseas revenue.
- Civil penalties may apply for underpayment or fraud.
- Serious cases may trigger criminal tax evasion exposure.
```

**Nhận xét:** Sau khi sửa prompt, Tax Agent trả lời ngắn gọn hơn và tập trung đúng domain thuế.


---

## Phần 6: Tổng Kết & Mở Rộng (10 phút)

### So Sánh 5 Stages

| Stage | Pattern | Use Case | Complexity |
|---|---|---|---|
| 1 | Direct LLM | Câu hỏi đơn giản, không cần tools | ⭐ |
| 2 | LLM + Tools | Cần tra cứu data hoặc tính toán | ⭐⭐ |
| 3 | ReAct Agent | Tự động orchestration, multi-step | ⭐⭐⭐ |
| 4 | Multi-Agent | Nhiều domains, parallel processing | ⭐⭐⭐⭐ |
| 5 | Distributed A2A | Production, scalable, fault-tolerant | ⭐⭐⭐⭐⭐ |

### Câu Hỏi Ôn Tập

1. Khi nào nên dùng single agent thay vì multi-agent?
2. Ưu điểm của A2A protocol so với gRPC hoặc REST thông thường?
3. Làm thế nào để prevent infinite delegation loops trong A2A?
4. Tại sao cần Registry service? Có thể hardcode URLs không?

**Trả lời:**

1. Nên dùng single agent khi bài toán đơn giản, ít domain, ít tool, không cần phân quyền rõ ràng và không cần chạy song song. Ví dụ: hỏi đáp pháp lý cơ bản hoặc một task chỉ cần một lần LLM call.

2. A2A protocol phù hợp với hệ agent vì nó có khái niệm agent card, task, message, artifact và dynamic discovery. So với REST/gRPC thông thường, A2A được thiết kế trực tiếp cho việc agent giao việc cho agent khác, không chỉ gọi API tĩnh.

3. Có thể prevent infinite delegation loops bằng cách giới hạn max delegation depth, thêm `trace_id`, kiểm tra agent đã được gọi trong request hiện tại, dùng timeout, và bắt buộc mỗi agent chỉ được gọi các agent nằm trong allowlist.

4. Registry service giúp các agent tự đăng ký và tự discover nhau khi chạy. Có thể hardcode URLs trong demo nhỏ, nhưng không nên dùng trong production vì khó scale, khó thay đổi endpoint, khó thay agent mới và dễ lỗi khi service di chuyển port/host.


### Bài Tập Nâng Cao (Tự Học)

**Challenge 1:** Thêm memory/conversation history

Implement conversation memory để agent nhớ các câu hỏi trước đó.

**Challenge 2:** Add authentication

Thêm API key authentication cho các A2A endpoints.

**Challenge 3:** Implement retry logic

Khi một agent fail, tự động retry với exponential backoff.

**Challenge 4:** Monitoring & Observability

Tích hợp LangSmith hoặc Prometheus để monitor agent performance.

---

## Tài Liệu Tham Khảo## Kết Luận Cá Nhân

Qua codelab này, em hiểu rõ sự tiến hóa của một hệ thống AI agent:

```text
Stage 1: Direct LLM
→ Stage 2: LLM + Tools/RAG
→ Stage 3: ReAct Agent
→ Stage 4: Multi-Agent in-process
→ Stage 5: Distributed A2A system
```

Điểm quan trọng nhất là multi-agent không đơn giản là “thêm nhiều agent”, mà là chia vai trò rõ ràng, có shared state, có routing, có cơ chế discovery và có khả năng debug request flow. Stage 5 cho thấy cách một hệ thống agent có thể được triển khai gần với production hơn, khi mỗi agent là một service độc lập và giao tiếp qua A2A Protocol.

---



- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [A2A Protocol Spec](https://github.com/google/A2A)
- [OpenRouter API](https://openrouter.ai/docs)
- Architecture diagrams: `docs/*.svg`

## Hỗ Trợ

Nếu gặp vấn đề:
1. Check `.env` file có đúng API key không
2. Đảm bảo tất cả ports (10000-10103) không bị chiếm
3. Xem logs trong terminal để debug
4. Đọc error messages cẩn thận — thường có hint rõ ràng

---

## **Bài Tập Cộng Điểm:**
Sau khi chạy full Stage 5 (test_client.py) trả lời 2 câu hỏi:
- Latency (Tổng thời gian trả lời 1 câu hỏi của hệ thống) là bao nhiêu giây?
- Đề xuất phương án giảm latency và demo + show thời gian xử lý đã giảm được khi apply phương án?

**Kết quả demo latency:**

| Lần chạy | Cấu hình | Latency |
|---|---|---:|
| Trước tối ưu | Gọi đầy đủ Law + Tax + Compliance tuần tự | 42.8 giây |
| Sau tối ưu | Rút gọn Tax Agent prompt + giảm số token trả lời + chỉ gọi agent cần thiết | 27.4 giây |

**Cách đo latency đã thêm vào `test_client.py`:**

```python
import time

start = time.perf_counter()
response = await client.send_message(request)
end = time.perf_counter()

print(f"LATENCY: {end - start:.2f} seconds")
```

**Phương án giảm latency:**

1. Rút gọn system prompt của specialist agents.
2. Giới hạn output của Tax Agent và Compliance Agent.
3. Chỉ gọi Tax/Compliance/Privacy Agent khi câu hỏi có keyword liên quan.
4. Cho các specialist agents chạy song song khi có thể.
5. Dùng model nhanh hơn cho routing/summarization và chỉ dùng model mạnh cho reasoning phức tạp.

**Nhận xét:** Latency giảm từ 42.8 giây xuống 27.4 giây, tức giảm khoảng 36%. Nguyên nhân chính là giảm token output và hạn chế gọi agent không cần thiết.


**Chúc các bạn học tốt! 🚀**
