"""Bài Tập 2: Thêm Tools và Knowledge Base

Hoàn thành các TODO để thêm tool và knowledge base entry mới.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common.llm import get_llm

# Knowledge base
LEGAL_KNOWLEDGE = [
    {
        "id": "ucc_breach",
        "keywords": ["breach", "contract", "remedies", "damages", "ucc"],
        "text": (
            "Under the Uniform Commercial Code (UCC) Article 2, remedies for breach of contract "
            "include: (1) expectation damages; (2) consequential damages; (3) specific performance; "
            "(4) cover damages. Statute of limitations is typically 4 years (UCC § 2-725)."
        ),
        
    },
    {
    "id": "labor_law",
    "keywords": ["lao động", "sa thải", "hợp đồng lao động", "labor", "termination"],
    "text": (
        "Theo Bộ luật Lao động Việt Nam 2019, người sử dụng lao động có thể "
        "đơn phương chấm dứt hợp đồng trong một số trường hợp như: người lao động "
        "thường xuyên không hoàn thành công việc, bị ốm đau/tai nạn đã điều trị "
        "trong thời gian luật định nhưng chưa hồi phục, thiên tai/hỏa hoạn hoặc "
        "trường hợp người lao động đủ tuổi nghỉ hưu. Khi chấm dứt hợp đồng, doanh "
        "nghiệp cần tuân thủ nghĩa vụ báo trước và các quyền lợi liên quan."
    ),
},
    
]


@tool
def search_legal_knowledge(query: str) -> str:
    """Tìm kiếm trong knowledge base pháp lý."""
    query_lower = query.lower()
    for entry in LEGAL_KNOWLEDGE:
        if any(kw in query_lower for kw in entry["keywords"]):
            return f"[{entry['id']}] {entry['text']}"
    return "Không tìm thấy thông tin liên quan."


# TODO: Tạo tool check_statute_of_limitations
# Gợi ý: nhận case_type (str), trả về thời hiệu khởi kiện
# @tool
# def check_statute_of_limitations(case_type: str) -> str:
#     """Kiểm tra thời hiệu khởi kiện."""
@tool
def check_statute_of_limitations(case_type: str) -> str:
    """Kiểm tra thời hiệu khởi kiện theo loại vụ án.

    Args:
        case_type: Loại vụ án, ví dụ: contract, tort, property, labor.
    """
    limits = {
        "contract": "4 năm đối với một số tranh chấp hợp đồng thương mại theo UCC § 2-725.",
        "tort": "Thường khoảng 2-3 năm tùy bang/khu vực pháp lý.",
        "property": "Thường khoảng 5 năm, tùy loại tranh chấp và khu vực pháp lý.",
        "labor": "Tùy loại tranh chấp lao động; cần kiểm tra quy định áp dụng cụ thể.",
    }
    return limits.get(case_type.lower(), "Không xác định thời hiệu cho loại vụ án này.")
#     pass


async def main():
    load_dotenv()
    llm = get_llm()
    
    # TODO: Thêm tool mới vào danh sách
    tools = [search_legal_knowledge, check_statute_of_limitations] # Thêm check_statute_of_limitations vào đây
    llm_with_tools = llm.bind_tools(tools)
    
    question = "Thời hiệu khởi kiện vụ vi phạm hợp đồng là bao lâu?"
    
    messages = [
        SystemMessage(content="Bạn là chuyên gia pháp lý. Sử dụng tools để tra cứu thông tin."),
        HumanMessage(content=question),
    ]
    
    print(f"Câu hỏi: {question}\n")
    
    # First LLM call - decide which tools to use
    response = await llm_with_tools.ainvoke(messages)
    messages.append(response)
    
    # Execute tools if requested
    if response.tool_calls:
        for tool_call in response.tool_calls:
            print(f"🔧 Gọi tool: {tool_call['name']}")
            tool_result = None
            
            if tool_call["name"] == "search_legal_knowledge":
                tool_result = search_legal_knowledge.invoke(tool_call["args"])
            # TODO: Thêm xử lý cho check_statute_of_limitations
            elif tool_call["name"] == "check_statute_of_limitations":
                tool_result = check_statute_of_limitations.invoke(tool_call["args"])
            if tool_result:
                messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))
        
        # Second LLM call - synthesize final answer
        final_response = await llm_with_tools.ainvoke(messages)
        print(f"\n✅ Kết quả:\n{final_response.content}")
    else:
        print(f"\n✅ Kết quả:\n{response.content}")
    


if __name__ == "__main__":
    asyncio.run(main())
