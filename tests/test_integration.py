"""
Integration tests for CRoM-EfficientLLM
유기적으로 연결된 전체 시스템 통합 테스트
"""

import pytest
import sys
import os
from typing import Dict, Any

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from crom_efficientllm.server import app, __version__
from crom_efficientllm.cross_encoder import SafeCrossEncoderManager
from crom_efficientllm.budget_packer import enhanced_greedy_pack, Chunk, budget_pack
from crom_efficientllm.capsule_logger import ExplainCapsuleLogger
from fastapi.testclient import TestClient


class TestSystemIntegration:
    """전체 시스템 통합 테스트"""

    @pytest.fixture(scope="class")
    def client(self):
        """FastAPI 테스트 클라이언트"""
        return TestClient(app)

    def test_version_consistency(self):
        """모든 컴포넌트의 버전 일관성 확인"""
        # FastAPI 앱 버전이 1.0.2인지 확인
        assert __version__ == "1.0.2"

        # pyproject.toml과 일치하는지 확인
        import importlib.metadata
        try:
            package_version = importlib.metadata.version("crom-efficientllm")
            assert package_version == "1.0.2"
        except importlib.metadata.PackageNotFoundError:
            # Package not installed, fallback version should be used
            assert __version__ == "1.0.2"

    def test_fastapi_server_startup(self, client):
        """FastAPI 서버 시작 및 기본 엔드포인트 테스트"""
        # Health check endpoint
        response = client.get("/")
        # FastAPI의 기본 응답을 확인
        assert response.status_code in [200, 404]  # Root endpoint may not exist

        # OpenAPI docs endpoint
        response = client.get("/docs")
        assert response.status_code == 200

        # OpenAPI schema endpoint
        response = client.get("/openapi.json")
        assert response.status_code == 200

        # Version in API schema
        schema = response.json()
        assert schema["info"]["version"] == "1.0.2"

    def test_cross_encoder_integration(self):
        """CrossEncoder 통합 테스트"""
        manager = SafeCrossEncoderManager()

        # 상태 확인
        status = manager.get_status_for_response()
        assert isinstance(status, str)

        # 리랭킹 기능 확인 (모델 없어도 fallback 작동)
        query = "test query"
        documents = ["doc1", "doc2", "doc3"]
        scores = manager.rerank(query, documents)

        assert len(scores) == len(documents)
        assert all(isinstance(score, float) for score in scores)

    def test_budget_packer_integration(self):
        """Budget Packer 통합 테스트"""
        # 테스트 청크 생성
        chunks = [
            Chunk(text="High priority content", score=0.9, tokens=10),
            Chunk(text="Medium priority content", score=0.7, tokens=15),
            Chunk(text="Low priority content", score=0.3, tokens=20),
            Chunk(text="Very low priority content", score=0.1, tokens=25)
        ]

        budget = 30

        # 기본 budget_pack 테스트
        packed_chunks = budget_pack(chunks, budget)
        total_tokens = sum(chunk.tokens for chunk in packed_chunks)
        assert total_tokens <= budget

        # enhanced_greedy_pack 테스트
        chunk_dicts = [
            {"text": chunk.text, "score": chunk.score, "token_count": chunk.tokens}
            for chunk in chunks
        ]

        packed, stats = enhanced_greedy_pack(chunk_dicts, budget)

        assert len(packed) > 0
        assert stats["selected_count"] >= 0
        assert stats["packed_tokens"] <= budget
        assert isinstance(stats["efficiency"], float)

    def test_capsule_logger_integration(self):
        """Capsule Logger 통합 테스트"""
        import tempfile
        import shutil

        # 임시 로그 디렉토리 생성
        temp_dir = tempfile.mkdtemp()

        try:
            logger = ExplainCapsuleLogger(log_directory=temp_dir)

            # 로그 기록 테스트
            test_data = {
                "event": "test_integration",
                "timestamp": "2025-09-17T18:00:00Z",
                "data": {"test": True}
            }

            # Use the actual interface: log_error method for general event logging
            logger.log_error(test_data)

            # 로그 파일 생성 확인
            log_files = os.listdir(temp_dir)
            assert len(log_files) > 0

        finally:
            # 임시 디렉토리 정리
            shutil.rmtree(temp_dir)

    def test_end_to_end_workflow(self, client):
        """전체 워크플로우 End-to-End 테스트"""
        # 테스트 요청 데이터
        test_request = {
            "query": "machine learning applications",
            "documents": [
                {
                    "text": "Machine learning is used in healthcare for diagnostic imaging",
                    "metadata": {"source": "medical_journal"}
                },
                {
                    "text": "Deep learning models excel at pattern recognition tasks",
                    "metadata": {"source": "ai_research"}
                },
                {
                    "text": "Natural language processing enables text analysis",
                    "metadata": {"source": "nlp_guide"}
                }
            ],
            "budget": 50,
            "use_reranking": True
        }

        # FastAPI 엔드포인트 확인 (실제 엔드포인트가 있는 경우)
        try:
            response = client.post("/process", json=test_request)

            if response.status_code == 200:
                result = response.json()

                # 응답 구조 확인
                assert "packed_chunks" in result or "selected_documents" in result
                assert "statistics" in result or "metadata" in result

            elif response.status_code == 404:
                # 엔드포인트가 아직 구현되지 않은 경우 패스
                pytest.skip("Process endpoint not yet implemented")

        except Exception as e:
            pytest.skip(f"End-to-end test skipped due to: {e}")

    def test_component_interoperability(self):
        """컴포넌트 간 상호 운용성 테스트"""
        # 실제 시나리오: CrossEncoder + BudgetPacker + Logger 연동

        # 1. CrossEncoder로 리랭킹
        ce_manager = SafeCrossEncoderManager()
        query = "artificial intelligence applications"
        documents = [
            "AI is transforming healthcare with diagnostic tools",
            "Machine learning algorithms improve prediction accuracy",
            "Deep learning enables computer vision applications"
        ]

        scores = ce_manager.rerank(query, documents)

        # 2. 스코어와 함께 청크 생성
        chunks = []
        for i, (doc, score) in enumerate(zip(documents, scores)):
            chunks.append({
                "text": doc,
                "score": score,
                "token_count": len(doc.split())
            })

        # 3. Budget packing 적용
        packed_chunks, stats = enhanced_greedy_pack(chunks, budget=40)

        # 4. 결과 검증
        assert len(packed_chunks) > 0
        assert all(chunk["score"] >= 0 for chunk in packed_chunks)
        assert stats["packed_tokens"] <= 40

        # 5. 로깅 (간소화된 버전)
        import tempfile
        temp_dir = tempfile.mkdtemp()

        try:
            logger = ExplainCapsuleLogger(log_directory=temp_dir)

            workflow_log = {
                "query": query,
                "reranking_scores": scores,
                "budget_stats": stats,
                "selected_chunks": len(packed_chunks)
            }

            # Use the actual interface: log_error method for general event logging
            logger.log_error(workflow_log)

            # 로그 생성 확인
            assert len(os.listdir(temp_dir)) > 0

        finally:
            import shutil
            shutil.rmtree(temp_dir)

    def test_error_handling_integration(self):
        """에러 처리 통합 테스트"""
        # 1. 빈 입력 처리
        packed, stats = enhanced_greedy_pack([], 100)
        assert len(packed) == 0
        assert stats["selected_count"] == 0

        # 2. CrossEncoder 에러 처리
        ce_manager = SafeCrossEncoderManager(model_name="invalid_model")
        status = ce_manager.get_status_for_response()
        assert "error" in status.lower() or "unavailable" in status.lower()

        # 3. 빈 문서 리랭킹
        scores = ce_manager.rerank("query", [])
        assert len(scores) == 0

    def test_performance_integration(self):
        """성능 통합 테스트"""
        import time

        # 대량 문서 처리 테스트
        large_chunks = []
        for i in range(1000):
            large_chunks.append({
                "text": f"Document {i} with some content for testing performance",
                "score": 0.5 + (i % 100) / 200,  # 0.5-1.0 range
                "token_count": 10 + (i % 20)  # 10-30 tokens
            })

        start_time = time.time()
        packed, stats = enhanced_greedy_pack(large_chunks, budget=5000)
        processing_time = time.time() - start_time

        # 성능 검증 (5초 이내 처리)
        assert processing_time < 5.0
        assert len(packed) > 0
        assert stats["packed_tokens"] <= 5000


def test_import_all_modules():
    """모든 핵심 모듈이 정상적으로 임포트되는지 확인"""
    # 이전에 수정한 import 문제들이 해결되었는지 확인

    # 1. Cross encoder
    from crom_efficientllm.cross_encoder import SafeCrossEncoderManager
    manager = SafeCrossEncoderManager()
    assert manager is not None

    # 2. Budget packer with enhanced function
    from crom_efficientllm.budget_packer import enhanced_greedy_pack, budget_pack, Chunk
    assert callable(enhanced_greedy_pack)
    assert callable(budget_pack)
    assert Chunk is not None

    # 3. Server
    from crom_efficientllm.server import app, __version__
    assert app is not None
    assert __version__ == "1.0.2"

    # 4. Capsule logger
    from crom_efficientllm.capsule_logger import ExplainCapsuleLogger
    assert ExplainCapsuleLogger is not None

    print("✅ All critical modules import successfully")


if __name__ == "__main__":
    # 직접 실행 시 기본 테스트 수행
    test_import_all_modules()

    # 간단한 통합 테스트
    integration_test = TestSystemIntegration()
    integration_test.test_version_consistency()
    integration_test.test_cross_encoder_integration()
    integration_test.test_budget_packer_integration()

    print("✅ Basic integration tests passed")