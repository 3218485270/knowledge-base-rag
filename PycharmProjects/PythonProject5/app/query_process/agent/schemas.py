from pydantic import BaseModel, Field
from typing import List, Optional

class ItemExtraction(BaseModel):
    """用于从用户回复中解析商品名称和改写问题的 Schema"""
    item_names: List[str] = Field(description="提取出的商品名称列表，不能重复，无法确定则为空列表")
    rewritten_query: str = Field(description="结合了商品名称，改写后的独立完整问题")


class ItemChoiceResolution(BaseModel):
    """用于从用户回复中解析所选商品的 Schema"""
    chosen_item: str = Field(
        default="",
        description="从候选列表中匹配出的商品名。如果用户未明确选择或指代不清，返回空字符串"
    )