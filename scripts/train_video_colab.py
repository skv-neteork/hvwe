"""
Универсальный скрипт обучения HVWE v7.6.1 на любом видео (Google Colab T4 или локальный ПК).
"""
import argparse, json, cv2
import numpy as np
from PIL import Image
from hvwe import RightHemisphere
from hvwe_adapters import HVWETextBridge, EpisodeNarrator
from hvwe_adapters.cortex_knowledge import CortexAgentLoop, QwenColabBackend, HeuristicCortexBackend


def run_video_training(video_path: str, db_path: str = "hvwe_world.db", mode: str = "stage1",
                       model_id: str = "Qwen/Qwen2.5-7B-Instruct", max_sec: float = 45.0,
                       sample_fps: float = 10.0, reflect_every_sec: float = 10.0,
                       min_reflect_sec: float = 4.0, yolo_model: str = "yolov8m.pt",
                       custom_classes: str = "", clip_refresh_every: int = 1):
    from ultralytics import YOLO
    from hvwe_adapters.vision_yolo_clip import CLIPVisionAdapter, DepthProvider, Simple3DTracker, VisionSensoryAdapter

    print(f"[1/4] Инициализация HVWE v7.6.1 (SQLite: {db_path}, зрение: {yolo_model}, CLIP шаг: {clip_refresh_every})...")
    brain = RightHemisphere(memory_path=db_path, vector_dim=512, dt=1.0 / sample_fps)
    detector = YOLO(yolo_model)
    if custom_classes.strip() and hasattr(detector, "set_classes"):
        cls_list = [c.strip() for c in custom_classes.split(",") if c.strip()]
        detector.set_classes(cls_list)
        print(f"      Задан словарь детектора: {cls_list}")

    clip_ad = CLIPVisionAdapter()
    depth_pr = DepthProvider(load_mono=True)
    tracker = Simple3DTracker(threshold_m=2.5, max_missing_ticks=30)
    vision = VisionSensoryAdapter(
        detector, clip_ad, depth_pr, tracker,
        compensate_camera=True, clip_refresh_every=clip_refresh_every,
    )
    bridge = HVWETextBridge(brain.core, essence_dim=512, text_encoder=clip_ad.encode_text)
    narrator = EpisodeNarrator(bridge)

    cortex = None
    if mode == "stage2":
        print(f"[2/4] Подключение Коры (LLM: {model_id}, 4-bit)...")
        backend = HeuristicCortexBackend() if model_id == "heuristic" else QwenColabBackend(model_id=model_id, load_in_4bit=True)
        cortex = CortexAgentLoop(brain, bridge, llm_backend=backend)
    else:
        print("[2/4] Режим stage1: чистая работа Правого полушария БЕЗ LLM.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(src_fps / sample_fps)))
    last_reflect_t, frame_idx = 0.0, 0
    significant_since_reflect = False

    print(f"[3/4] Прогон видео {video_path} (до {max_sec:.0f} сек, {sample_fps:.0f} Гц)...")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t_sec = frame_idx / src_fps
            frame_idx += 1
            if t_sec > max_sec:
                break
            if (frame_idx - 1) % step_frames != 0:
                continue

            pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pulses = vision.poll(pil_img, timestamp=t_sec)
            out = brain.step(pulses, dt=1.0 / sample_fps)

            for p in pulses:
                iid = brain.core.ext_refs.get((p.source_type_id, p.external_ref))
                if iid is not None and iid in brain.core.instances:
                    inst = brain.core.instances[iid]
                    if iid not in bridge.id_to_name and p.name:
                        bridge.bind_instance(f"{p.name} #{iid}", iid, inst.blueprint_id)
                    narrator.ingest_pulse(p.external_ref, bridge.clean_concept_label(p.name or "объект"),
                                          inst.essence, inst.coords, inst.velocity, inst.props[:3], t_sec)
            narrator.ingest_relations(brain, t_sec)

            for ce in out.get("causal_events", []):
                if ce.get("type") == "agency_detected":
                    aid = ce["agent_id"]
                    print(f"  [t={t_sec:04.1f}с] Физика определила живого агента: #{aid} ({bridge.get_name(aid)})")
            for sr in out.get("social_relations", []):
                st = sr.get("type")
                if st == "OBJECT_TRANSFER":
                    significant_since_reflect = True
                    print(f"  [t={t_sec:04.1f}с] Переход объекта #{sr['object']}: #{sr['from_agent']} -> #{sr['to_agent']} (color_dist={sr['color_dist']})")
                elif st == "TRAJECTORY_ATTRACTOR":
                    significant_since_reflect = True
                    print(f"  [t={t_sec:04.1f}с] Точка притяжения #{sr['zone_id']} в {sr['center']}м (визитов: {sr['visits']})")
                elif st == "COLLECTIVE_SHIFT":
                    significant_since_reflect = True
                    print(f"  [t={t_sec:04.1f}с] Коллективный разворот {sr['count']} агентов ({sr['agent_ids']})")

            if cortex is not None:
                for item in cortex.handle_identify_requests(max_per_call=2):
                    if not item.get("cached"):
                        print(f"  [t={t_sec:04.1f}с] Кора -> карточка bp={item['bp_id']} ({item['label']}): масса={item['mass_kg']}кг, {item['props']}")
                for vu in cortex.verify_hypotheses_tick(out):
                    if vu["verdict"] in ("CONFIRMED", "DEBUNKED"):
                        significant_since_reflect = True
                    print(f"  [t={t_sec:04.1f}с] SPRT: {vu['law']} -> {vu['verdict']} ({vu['reason']})")

                dt_ref = t_sec - last_reflect_t
                should_wake = (dt_ref >= reflect_every_sec) or (significant_since_reflect and dt_ref >= min_reflect_sec)
                if should_wake:
                    last_reflect_t = t_sec
                    significant_since_reflect = False
                    rep = cortex.reflect_episode()
                    if rep.get("ok"):
                        print(f"  [t={t_sec:04.1f}с] Кора осмыслила эпизод: группы={rep['applied_groups']}, правила_A->B={rep['queued_hypotheses']}, выводы={rep['new_rules']}")
                    else:
                        print(f"  [t={t_sec:04.1f}с] Ошибка ответа Коры ({rep.get('error')}): {rep.get('raw_reply', '')[:160]}")
    finally:
        cap.release()

    print("\n[4/4] Итоги эпизода и ночной Replay-сон (sleep_consolidate)...")
    print(bridge.format_world_digest(brain))
    if cortex is not None:
        if cortex.identify_log:
            print("\nКАРТОЧКИ НОВЫХ КЛАССОВ (IDENTIFY_NEW_OBJECT — строго 1 запрос на класс):")
            for it in cortex.identify_log:
                print(f"  • bp={it['bp_id']} ({it['label']}): масса={it['mass_kg']}кг, props={it['props']}")
        if cortex.group_assignments:
            print("\nВЫВЕДЕННЫЕ ГРУППЫ АГЕНТОВ:")
            for aid, info in cortex.group_assignments.items():
                print(f"  • Агент #{aid}: {info['group']} (valence={info['valence']:+.1f})")
        if cortex.verification_log:
            print("\nИСТОРИЯ ПРОВЕРКИ ПРАВИЛ A->B (SPRT):")
            for v in cortex.verification_log[-10:]:
                print(f"  • Тик {v['tick']}: {v['law']} -> {v['verdict']} ({v['reason']})")
        if cortex.discovered_rules:
            print("\nВЫВЕДЕННЫЕ КОРОЙ ЗАКОНОМЕРНОСТИ СЦЕНЫ:")
            for r in cortex.discovered_rules:
                print(f"  • {r}")
    print("\nРезультат сна и сохранения в SQLite:", json.dumps(brain.sleep_consolidate(), ensure_ascii=False))
    brain.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--db", default="hvwe_world.db")
    ap.add_argument("--mode", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-sec", type=float, default=45.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--reflect-sec", type=float, default=10.0)
    ap.add_argument("--min-reflect-sec", type=float, default=4.0)
    ap.add_argument("--yolo", default="yolov8m.pt")
    ap.add_argument("--classes", default="")
    ap.add_argument("--clip-every", type=int, default=1, help="Запускать CLIP раз в N кадров (для экономии ресурсов на слабом железе)")
    args = ap.parse_args()
    run_video_training(
        args.video, args.db, args.mode, args.model, args.max_sec,
        args.fps, args.reflect_sec, args.min_reflect_sec, args.yolo, args.classes, args.clip_every,
    )
