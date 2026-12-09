import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
for i in range(15):
    s = r["steps"][str(i)]; m = s.get("metadata", {})
    print(i, s.get("fact_id"), m.get("self_edit_fallback"), m.get("self_edit_fallback_reason"),
          m.get("self_edit_new_tokens"), m.get("self_edit_hit_limit"),
          repr(m.get("self_edit_raw", "")[:200]))
