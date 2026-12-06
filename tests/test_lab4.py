# NOTE: task 1

# from src.lab4_search.dense import dense_search
#
# hits = dense_search("Mark Twain Mississippi river steamboat", top_k=5)
# for h in hits:
#     print(f"#{h['rank']} | {h['chunk_id']} | score={h['score']:.4f} | {h['title']}")
#
#

# NOTE: task 3

# from src.lab4_search.hybrid import hybrid_search
#
# for q in [
#     "Mark Twain Mississippi river steamboat",
#     "Ernest Hemingway Lost Generation Paris bullfighting",
# ]:
#     print("=" * 70)
#     print("QUERY:", q)
#     for item in hybrid_search(q, top_k=5, k=60):
#         print(
#             f"#{item["rank"]} {item["chunk_id"]} | rrf={item["rrf_score"]:.6f} "
#             f"| dense_rank={item["dense_rank"]} | bm25_rank={item["bm25_rank"]} | {item["title"]}"
#         )

# NOTE: task 4

# from src.lab4_search.hybrid import hybrid_search
# from src.lab4_search.generator import generate_answer
#
# q = "How was Mark Twain connected to steamboats on the Mississippi River?"
# hits = hybrid_search(q, top_k=5, k=60)
# res = generate_answer(q, hits, model="qwen2.5:3b", max_chunks=5)
# print(res["answer"])

# NOTE: task 5

import json
from src.lab4_search.hybrid import hybrid_search
from src.lab4_search.contract import generate_with_contract

q = "How was Mark Twain connected to steamboats on the Mississippi River?"
hits = hybrid_search(q, top_k=5, k=60)
res = generate_with_contract(q, hits, model="qwen2.5:3b", max_chunks=5)
print(json.dumps(res, ensure_ascii=False, indent=2))
