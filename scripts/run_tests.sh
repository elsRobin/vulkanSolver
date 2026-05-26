#!/bin/bash
# VulkanPCG 功能测试套件 (Linux/macOS)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
TEST_LOG="${BUILD_DIR}/test_results.log"
REPORT_FILE="${BUILD_DIR}/test_report.json"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

pass_count=0
fail_count=0
skip_count=0

run_test() {
    local name="$1"
    local exe="$2"
    local num="$3"

    echo ""
    echo "[$num] 运行 $name 测试..."

    if [ -f "${BUILD_DIR}/${exe}" ]; then
        if "${BUILD_DIR}/${exe}" > /dev/null 2>&1; then
            echo -e "  ${GREEN}[PASS]${NC} $name 测试通过"
            ((pass_count++))
        else
            echo -e "  ${RED}[FAIL]${NC} $name 测试失败"
            ((fail_count++))
        fi
    else
        echo -e "  ${YELLOW}[SKIP]${NC} ${exe} 未构建"
        ((skip_count++))
    fi
}

echo "============================================"
echo "  VulkanPCG 功能测试套件"
echo "============================================"

if [ ! -d "$BUILD_DIR" ]; then
    echo "[ERROR] 构建目录不存在: $BUILD_DIR"
    echo "请先运行: mkdir build && cd build && cmake .. && make"
    exit 1
fi

cd "$BUILD_DIR"

# 运行统一测试框架
run_test "统一测试框架" "testRunner" "1"

# 运行各模块测试
run_test "BLAS" "testBLAS_mini" "2"
run_test "SpMV" "testVulkanSpMV_standalone" "3"
run_test "预条件器" "testPrecond_mini" "4"
run_test "Block-Diagonal" "testBlockDiag_mini" "5"
run_test "ILU" "testILU_mini" "6"
run_test "矩阵装配" "testAssemble_mini" "7"
run_test "PBiCG Kernel" "testPbicgKernel" "8"

echo ""
echo "============================================"
echo "  测试完成"
echo "    通过: $pass_count"
echo "    失败: $fail_count"
echo "    跳过: $skip_count"
if [ -f "$REPORT_FILE" ]; then
    echo "  报告文件: $REPORT_FILE"
fi
echo "============================================"

if [ $fail_count -gt 0 ]; then
    exit 1
fi
