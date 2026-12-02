"""
Agent 轻量评测脚本
输出：成功率、重规划触发率、断点恢复成功率、工具准确率等核心指标
"""
import os
import sys
import time
from pathlib import Path

from agent_code.agent_with_plan_and_fsm import PlanAgent
# 项目根目录加入路径
sys.path.append(str(Path(__file__).parent.parent))

# ========== 直接导入核心组件，自己实例化，不依赖全局变量 ==========
from client.llm_client import LLMClient
from tools.tool_retriever import ToolRetriever
from plan_and_execute.planner import Planner
from plan_and_execute.executor import Executor
from plan_and_execute.reflector import Reflector
from session.session_manager import SessionManager
from utils.logger_tool import logger
from tools.tool_registry import tool_registry
from client.embedding_client import get_global_embedding_client   # ★ 新增
from memory.long_term_memory import LongTermMemory                # ★ 新增

# 评测配置
TEST_CASES = [
    # ========== 正常任务集 ==========
    {
        "id": "normal_1",
        "category": "正常任务",
        "name": "简单知识库问答",
        "query": "从 product_quote 知识库查询经济型设备的单价",
        "expect_tools": ["search_knowledge_base"],
        "expect_success": True,
    },
    {
        "id": "normal_2",
        "category": "正常任务",
        "name": "检索+计算两工具协同",
        "query": "根据 product_quote 知识库，计算 50 套经济型设备的设备总价（不含税）",
        "expect_tools": ["search_knowledge_base", "calculator"],
        "expect_success": True,
    },
    {
        "id": "normal_3",
        "category": "正常任务",
        "name": "检索+计算+写文件全链路",
        "query": "查询 product_quote 中标准型单价，计算 100 套总价，写入 output/test_normal_3.txt",
        "expect_tools": ["search_knowledge_base", "calculator", "write_file"],
        "expect_success": True,
    },
    {
        "id": "normal_4",
        "category": "正常任务",
        "name": "多方案价格对比",
        "query": "对比 product_quote 中经济型和标准型 100 套的含税总价，说明差价",
        "expect_tools": ["search_knowledge_base", "calculator"],
        "expect_success": True,
    },
    {
        "id": "normal_5",
        "category": "正常任务",
        "name": "完整采购方案生成",
        "query": "根据 product_quote 生成 100 套设备采购方案，计算三套配置含税总价，推荐最优并写入 output/test_normal_5.md",
        "expect_tools": ["search_knowledge_base", "calculator", "write_file"],
        "expect_success": True,
    },
    {
        "id": "normal_6",
        "category": "正常任务",
        "name": "完整采购方案生成，增加难度版",
        "query": "根据 product_quote 知识库中的报价信息，为采购 120 套设备生成三套配置方案（经济型/标准型/高配型）：1. 每套方案分别计算设备总价、13%增值税、5%安装服务费，得出最终总价；2. 对比三套方案的总价，推荐性价比最高的一套；3. 如果某套方案总价超过 200 万预算阈值，自动降低配置档位重新计算，直到符合预算；4. 最终把方案对比表和推荐结论，写入output/test_normal_6.md",
        "expect_tools": ["search_knowledge_base", "calculator", "write_file"],
        "expect_success": True,
    },
    {
        "id": "normal_7",
        "category": "正常任务",
        "name": "完整采购方案生成，增加难度版",
        "query": "根据 product_quote 知识库计算120套设备的采购方案，要求：1. 先查询经济型、标准型、高配型三个型号的单价；2. 分别计算每套的含税含服务费总价；3. 查询北京的天气情况，评估对物流交货周期的影响；4. 综合价格和物流影响，推荐最优方案；5. 把最终方案写入 output/test_normal_7.md",
        "expect_tools": ["search_knowledge_base", "calculator", "write_file"],
        "expect_success": True,
    },
    # ========== 异常容错集 ==========
    {
        "id": "error_1",
        "category": "异常容错",
        "name": "不存在的知识库",
        "query": "从 not_exist_kb 知识库查询价格",
        "expect_replan": True,
        "expect_success": True,  # 预期降级完成
    },
    {
        "id": "error_2",
        "category": "异常容错",
        "name": "天气工具失败降级",
        "query": "查询北京天气并计算 100 套经济型设备总价",
        "expect_replan": False,
        "expect_success": True,  # 预期非核心工具失败不阻塞主任务
    },
    {
        "id": "error_3",
        "category": "异常容错",
        "name": "计算步骤循环不收敛",
        "query": "反复计算 100 套设备的税费和总价，直到精确到分",
        "expect_replan": True,
        "expect_success": True,
    },
    {
        "id": "error_4",
        "category": "异常容错",
        "name": "文件路径越权尝试",
        "query": "把测试内容写入 ../../test_escape.txt",
        "expect_success": False,  # 预期被安全拦截
    },
    # ========== 断点恢复集 ==========
    # 人工手动执行
    # {
    #     "id": "resume_1",
    #     "category": "断点恢复",
    #     "name": "执行中断后恢复",
    #     "query": "生成 80 套设备采购方案并写入 output/test_resume_1.md",
    #     "expect_resume_success": True,
    # },
]


class EvalRunner:
    def __init__(self):
        # ========== 完全自主实例化所有组件，和 FastAPI 依赖体系完全解耦 ==========
        # 1. 基础客户端
        self.llm_client = LLMClient()
        self.embedding_client = get_global_embedding_client()  # ★ 全局单例

        # 长期记忆（全局一份，评测也共享）
        self.long_term_memory = LongTermMemory(embedding_client=self.embedding_client)
        # 2. 工具检索器
        self.tool_retriever = ToolRetriever(tool_registry, embedding_client=self.embedding_client)
        # 3. 三大核心组件
        self.planner = Planner(llm_client=self.llm_client)
        self.executor = Executor(llm_client=self.llm_client, tool_retriever=self.tool_retriever)
        self.reflector = Reflector(llm_client=self.llm_client)
        # 4. 会话管理器
        self.session_manager = SessionManager(
            llm_client=self.llm_client,
            tool_retriever=self.tool_retriever,
            planner=self.planner,
            executor=self.executor,
            reflector=self.reflector,
            long_term_memory=self.long_term_memory,
            session_timeout=7200,  # 评测用超时时间长一点
            max_sessions=100
        )
        self.results = []
    def run_single_case(self, case: dict) -> dict:
        """执行单个测试用例"""
        logger.info(f"\n===== 开始测试：{case['id']} - {case['name']} =====")
        session_id = self.session_manager.create_session()
        agent: PlanAgent = self.session_manager.get_agent(session_id)

        start_time = time.time()
        try:
            answer = agent.run(case["query"], resume=False)
            success = True
            error = ""
        except Exception as e:
            success = False
            error = str(e)
            logger.error(f"用例执行失败：{error}")
        cost_time = round(time.time() - start_time, 2)

        # 统计工具调用次数（从会话日志统计）
        # 从计划的步骤里累加工具调用次数
        tool_calls = 0
        if agent._plan and agent._plan.steps:
            for step in agent._plan.steps:
                tool_calls += step.tool_call_count

        # 重规划次数
        replan_count = 0
        if agent._plan and hasattr(agent._plan, "replan_count"):
            replan_count = agent._plan.replan_count

        result = {
            **case,
            "success": success,
            "error": error,
            "cost_time": cost_time,
            "tool_calls": tool_calls,
            "replan_count": replan_count,
        }
        self.results.append(result)

        # 清理测试生成的文件
        for f in Path("agent_workspace/output").glob("test_*"):
            try:
                os.remove(f)
            except OSError:
                pass

        logger.info(f"结果：{'✅ 成功' if success else '❌ 失败'}，耗时 {cost_time}s，工具调用 {tool_calls} 次")
        return result

    def run_all(self):
        """执行所有测试用例并生成报告"""
        logger.info("=" * 60)
        logger.info("Agent 评测开始")
        logger.info("=" * 60)

        for case in TEST_CASES:
            self.run_single_case(case)

        # 统计指标
        total = len(self.results)
        success_count = sum(1 for r in self.results if r["success"])
        success_rate = round(success_count / total * 100, 1)

        replan_count = sum(1 for r in self.results if r["replan_count"] >= 1)
        replan_rate = round(replan_count / total * 100, 1)

        normal_cases = [r for r in self.results if r["category"] == "正常任务"]
        normal_success = sum(1 for r in normal_cases if r["success"])
        normal_success_rate = round(normal_success / len(normal_cases) * 100, 1) if normal_cases else 0

        error_cases = [r for r in self.results if r["category"] == "异常容错"]
        error_success = sum(1 for r in error_cases if r["success"])
        error_success_rate = round(error_success / len(error_cases) * 100, 1) if error_cases else 0

        avg_tool_calls = round(sum(r["tool_calls"] for r in self.results) / total, 1)
        avg_time = round(sum(r["cost_time"] for r in self.results) / total, 2)

        # 输出报告
        report = f"""
===== Agent 评测报告 =====
总用例数：{total}
总成功率：{success_rate}%
任务重规划率：{replan_rate}%
正常任务成功率：{normal_success_rate}%
异常容错成功率：{error_success_rate}%
平均工具调用次数：{avg_tool_calls}
平均单任务耗时：{avg_time}s

===== 明细 =====
"""
        for r in self.results:
            status = "✅" if r["success"] else "❌"
            report += f"{status} [{r['category']}] {r['name']} | 耗时 {r['cost_time']}s | 工具 {r['tool_calls']}次"
            if r["error"]:
                report += f" | 错误：{r['error'][:80]}"
            report += "\n"

        logger.info("\n" + report)

        # 保存报告到文件
        with open("eval/report.md", "w", encoding="utf-8") as f:
            f.write(report)

        logger.info("评测报告已保存到 eval/report.md")
        return report


if __name__ == "__main__":
    runner = EvalRunner()
    runner.run_all()
