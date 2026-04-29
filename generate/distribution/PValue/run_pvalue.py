from __future__ import annotations

from pvalue_fit_by_ks import main


def run() -> None:
    """作为入口运行分布拟合与出图流程（按 KS p-value 选择分布，输出到各活动的 PValue 文件夹）。"""
    main()


if __name__ == "__main__":
    run()
