"""WebVA-Agents (UPCEV + RAG-1) 4-Tab Interactive Streamlit Web Application (http://localhost:8501)."""

from __future__ import annotations

import html
import sqlite3
from uuid import uuid4
from webva_agents.projects import Project, Registry, file_digest, uploaded_log_name
import os
import csv
from datetime import datetime, timezone
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from webva_agents.config import AssetProfile, SecurityRequirementsConfig, TechStackConfig, load_config
from webva_agents.pipeline import WebVAPipeline
from webva_agents.reporting import (
    ReviewScopeError,
    checked_report_labels,
    evaluate_configurations,
    evaluate_report_against_ground_truth,
    export_report_bundle,
    extract_informational_ids_from_report,
    extract_predictions_from_report,
    infer_report_diagnostics,
    load_ground_truth_flexible,
    redact_secrets,
)
from webva_agents.schemas import VerifiedFinding, WebVAReport


def _resolve_default_config_path() -> Path | None:
    """Locate config.yaml from current working directory or package project root."""
    cwd_cfg = Path("config.yaml")
    if cwd_cfg.is_file():
        return cwd_cfg
    pkg_cfg = Path(__file__).resolve().parents[3] / "config.yaml"
    if pkg_cfg.is_file():
        return pkg_cfg
    return None


def highlight_evidence_html(text: str, evidence_quote: str) -> str:
    """Safely escape & redact HTTP text, then highlight exact evidence_quote with <mark>."""
    safe_text = redact_secrets(text or "")
    escaped_text = html.escape(safe_text)
    quote = redact_secrets((evidence_quote or "").strip())
    if len(quote) < 3:
        return f"<pre style='white-space:pre-wrap;font-size:12px;'>{escaped_text}</pre>"
    escaped_quote = html.escape(quote)
    if escaped_quote in escaped_text:
        highlighted = escaped_text.replace(
            escaped_quote,
            f"<mark style='background:#fde047;color:#0f172a;padding:1px 3px;border-radius:3px;'>{escaped_quote}</mark>",
        )
    else:
        highlighted = escaped_text
    return f"<pre style='white-space:pre-wrap;font-size:12px;'>{highlighted}</pre>"


def _all_findings(report: WebVAReport) -> list[VerifiedFinding]:
    return (
        list(report.verified_tp_findings)
        + list(report.uncertain_findings)
        + list(report.suppressed_fp_findings)
    )


def _ollama_endpoint(value: str) -> str:
    raw = value.strip().rstrip("/")
    url = httpx.URL(raw)
    if (not url.host or url.scheme not in ("http", "https") or url.userinfo
            or url.query or url.fragment or url.path not in ("/", "/api", "/api/tags", "/api/chat")
            or any(c.isspace() for c in raw)):
        raise ValueError("Nhập URL gốc của Ollama, không kèm thông tin đăng nhập.")
    if url.scheme == "http" and url.host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Dùng HTTPS cho Ollama trên Colab.")
    return str(url.copy_with(path="/")).rstrip("/")


def _ui_ollama_url(default: str, settings: Path) -> str:
    if os.environ.get("OLLAMA_BASE_URL", "").strip() or not settings.is_file():
        return default
    try:
        return _ollama_endpoint(settings.read_text(encoding="utf-8"))
    except (ValueError, OSError, httpx.InvalidURL):
        st.warning("Không đọc được URL Ollama đã lưu. Đang dùng cấu hình mặc định.")
        return default


def _check_ollama(endpoint: str, models: list[str]) -> bool:
    required = [m.strip() for m in models if m and m.strip()]
    try:
        response = httpx.get(f"{endpoint}/api/tags", timeout=8, follow_redirects=False)
        response.raise_for_status()
        entries = response.json()["models"]
        if not isinstance(entries, list):
            raise ValueError
        available = {entry["name"] for entry in entries}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        st.error("Không đọc được danh sách mô hình. Kiểm tra URL và phiên Colab.")
        return False
    missing = [m for m in required if m not in available and f"{m}:latest" not in available]
    if missing:
        st.warning("Đã kết nối. Chưa tìm thấy " + ", ".join(missing))
        return False
    st.success("Ollama đã liệt kê đủ mô hình. Chưa thử suy luận, embedding hay HTTP Replay.")
    return True


def _discover_preset_configs() -> dict[str, Path]:
    """Discover optional target YAML profiles under configs/ without hardcoding any app names."""
    presets: dict[str, Path] = {}
    roots = [Path(__file__).resolve().parents[3] / "configs", Path("configs").resolve()]
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.yaml")):
            presets.setdefault(p.name, p.resolve())
    return presets


def _infer_snippet_language(strategy: str, snippet: str) -> str | None:
    """Infer syntax highlighting language from remediation strategy and snippet content."""
    text = snippet or ""
    low = text.lower()
    if strategy == "config_hardening":
        if "secrule" in low or "header always set" in low or "<virtualhost" in low:
            return "apache"
        if "add_header " in low or "proxy_pass" in low or "location " in low:
            return "nginx"
        return None
    if "<?php" in low or "$_get" in low or "$_post" in low or "mysqli" in low or "->prepare(" in low:
        return "php"
    if "def " in text or ("import " in text and ":" in text):
        return "python"
    if "preparedstatement" in low or "public class " in text:
        return "java"
    if any(tok in text for tok in ("const ", "let ", "function ", "req.", "res.", "=>")):
        return "javascript"
    return None


def _render_tab_setup(registry, current, legacy) -> None:
    base_cfg = load_config(_resolve_default_config_path())
    st.subheader("Hồ sơ tài sản" if current else "Tạo dự án")
    if current:
        st.caption(f"Mã {current.project_id} · Hồ sơ phiên bản {current.revision}")
    if "project_saved" in st.session_state:
        st.success(st.session_state.pop("project_saved"))
    preset_map = _discover_preset_configs()
    preset_names = ["Tự nhập mới (trống)", *preset_map.keys()]
    selected_preset = (current.preset or preset_names[0]) if current else st.selectbox(
        "Hồ sơ mẫu (tùy chọn từ configs/*.yaml)",
        preset_names,
        index=0,
        help="Chọn hồ sơ cấu hình sẵn để điền nhanh tài sản & công nghệ, hoặc giữ trống để tự nhập mới.",
    )
    if current and selected_preset not in preset_names:
        st.error("Không tìm thấy hồ sơ mẫu đã lưu. Hãy kiểm tra thư mục configs.")
        return
    if selected_preset != "Tự nhập mới (trống)":
        active_cfg = load_config(preset_map[selected_preset])
        ap_default = active_cfg.asset_profile
        default_asset_name = ap_default.asset_name
        default_target_url = active_cfg.target.target_base_url
        default_excluded = ", ".join(active_cfg.target.excluded_paths)
        default_cr = ap_default.security_requirements.CR
        default_ir = ap_default.security_requirements.IR
        default_ar = ap_default.security_requirements.AR
        default_exposure = ap_default.exposure
        default_tier = ap_default.environment_tier
        default_mission = ap_default.mission_wellbeing
    else:
        active_cfg = base_cfg
        ap_default = AssetProfile()
        default_asset_name = ""
        default_target_url = ""
        default_excluded = ", ".join(base_cfg.target.excluded_paths)
        default_cr = "M"
        default_ir = "M"
        default_ar = "M"
        default_exposure = "internal"
        default_tier = "production"
        default_mission = "Medium"

    if current:
        ap_default = current.asset
        default_asset_name = ap_default.asset_name
        default_target_url = current.target
        default_excluded = ", ".join(current.exclusions.splitlines())
        req = ap_default.security_requirements
        default_cr, default_ir, default_ar = req.CR, req.IR, req.AR
        default_exposure, default_tier = ap_default.exposure, ap_default.environment_tier
        default_mission = ap_default.mission_wellbeing
    pk = f"{current.project_id}_{current.revision}" if current else "new_" + selected_preset
    asset_name = st.text_input(
        "Tên hệ thống",
        value=default_asset_name,
        placeholder="Nhập tên ứng dụng hoặc dự án",
        key=f"setup_asset_{pk}",
    )
    st.markdown("**Chấm mức độ quan trọng của tài sản**")
    level = {"H":"Cao", "M":"Trung bình", "L":"Thấp", "High":"Cao", "Medium":"Trung bình", "Low":"Thấp"}
    r1, r2, r3 = st.columns(3)
    req_opts = ["H", "M", "L"]
    def requirement(col, label, default_val, help_text):
        idx = req_opts.index(default_val) if default_val in req_opts else 1
        return col.selectbox(label, req_opts, index=idx, format_func=level.get, help=help_text, key=f"setup_{label}_{pk}")

    cr = requirement(r1, "Bảo mật (CR)", default_cr, "Mức ảnh hưởng nếu dữ liệu bị tiết lộ.")
    ir = requirement(r2, "Toàn vẹn (IR)", default_ir, "Mức ảnh hưởng nếu dữ liệu bị sửa trái phép.")
    ar = requirement(r3, "Sẵn sàng (AR)", default_ar, "Mức ảnh hưởng khi dịch vụ bị gián đoạn.")
    c1, c2, c3 = st.columns(3)
    exp_opts = ["internal", "internet_facing", "isolated_test"]
    tier_opts = ["production", "staging", "development"]
    mis_opts = ["High", "Medium", "Low"]
    exposure = c1.selectbox(
        "Phạm vi truy cập",
        exp_opts,
        index=exp_opts.index(default_exposure) if default_exposure in exp_opts else 0,
        format_func={"internal":"Nội bộ","internet_facing":"Internet","isolated_test":"Cô lập"}.get,
        key=f"setup_exp_{pk}",
    )
    env_tier = c2.selectbox(
        "Môi trường",
        tier_opts,
        index=tier_opts.index(default_tier) if default_tier in tier_opts else 0,
        format_func={"production":"Vận hành","staging":"Kiểm thử","development":"Phát triển"}.get,
        key=f"setup_tier_{pk}",
    )
    mission = c3.selectbox(
        "Tác động đến hoạt động",
        mis_opts,
        index=mis_opts.index(default_mission) if default_mission in mis_opts else 1,
        format_func=level.get,
        key=f"setup_mis_{pk}",
    )
    st.caption("Các mức đã chọn được dùng để tính điểm CVSS và xếp ưu tiên SSVC cho từng case.")
    with st.expander("Địa chỉ và phiên kiểm thử cục bộ", expanded=True):
        target_url = st.text_input(
            "URL cục bộ",
            value=default_target_url,
            placeholder="http://localhost:8080",
            key=f"setup_target_{pk}",
        )
        from urllib.parse import urlsplit
        auto_hosts: list[str] = []
        try:
            url = urlsplit(target_url.strip())
            local = url.scheme in ("http", "https") and url.hostname in ("localhost", "127.0.0.1") and not url.username
            if local:
                suffix = f":{url.port}" if url.port else ""
                auto_hosts.extend([f"localhost{suffix}", f"127.0.0.1{suffix}"])
                if url.port in (80, 443):
                    auto_hosts.extend(["localhost", "127.0.0.1"])
        except ValueError:
            local = False
        if target_url and not local:
            st.warning("Chỉ hỗ trợ phát lại HTTP trên localhost hoặc 127.0.0.1.")
        extra_allowed_hosts_str = st.text_input(
            "Allowed Hosts bổ sung (tùy chọn, phân tách bằng dấu phẩy)",
            value=", ".join(current.hosts.splitlines()) if current else "", key=f"hosts_{pk}",
            placeholder="vd: app-container:3000, localhost:3000",
            help="Mặc định tự khớp localhost và 127.0.0.1 theo cổng của URL cục bộ. Nhập thêm nếu tệp log quét dùng tên host hoặc cổng khác.",
        )
        allowed_hosts_list = list(
            dict.fromkeys(
                auto_hosts + [h.strip() for h in extra_allowed_hosts_str.split(",") if h.strip()]
            )
        )
        excluded_paths_str = st.text_input(
            "Đường dẫn loại trừ",
            value=default_excluded,
            key=f"setup_excl_{pk}",
        )
        auth_header_val = st.text_input(
            "Authorization Header (tùy chọn, ví dụ: Bearer ...)",
            value="",
            type="password", key=f"auth_{pk}",
        )
        default_cookie = ""
        cookie_str = st.text_input("Cookie (tùy chọn)", type="password", value=default_cookie, key=f"cookie_{pk}")

    with st.expander("Công nghệ và tường lửa"):
        ap = ap_default
        waf_opts = ["prevention", "detection"]
        w1, w2 = st.columns(2)
        waf_enabled = w1.checkbox("WAF đang bật", value=ap.waf_enabled, key=f"setup_waf_{pk}")
        waf_mode = w2.selectbox(
            "Chế độ WAF",
            waf_opts,
            index=waf_opts.index(ap.waf_mode or "prevention"),
            disabled=not waf_enabled,
            key=f"setup_wafm_{pk}",
        )

        t1, t2 = st.columns(2)
        lang = t1.text_input("Ngôn ngữ", value=ap.tech_stack.language, key=f"setup_lang_{pk}")
        framework = t2.text_input("Framework", value=ap.tech_stack.framework, key=f"setup_fw_{pk}")

        database = st.text_input("Cơ sở dữ liệu", value=ap.tech_stack.database, key=f"setup_db_{pk}")
        runtime = st.text_input("Môi trường thực thi", value=ap.tech_stack.runtime, key=f"setup_rt_{pk}")
        web_server = st.text_input("Máy chủ web", value=ap.tech_stack.web_server, key=f"setup_ws_{pk}")
    profile = AssetProfile(
        asset_name=asset_name.strip(),
        exposure=exposure,  # type: ignore[arg-type]
        environment_tier=env_tier,  # type: ignore[arg-type]
        security_requirements=SecurityRequirementsConfig(CR=cr, IR=ir, AR=ar),  # type: ignore[arg-type]
        mission_wellbeing=mission,  # type: ignore[arg-type]
        waf_enabled=waf_enabled,
        waf_mode=waf_mode if waf_enabled else None,  # type: ignore[arg-type]
        tech_stack=TechStackConfig(
            language=lang.strip(),
            framework=framework.strip(),
            database=database.strip(),
            runtime=runtime.strip(),
            web_server=web_server.strip(),
        ),
    )

    def save_profile():
        if any(ch in extra_allowed_hosts_str + excluded_paths_str for ch in ("@", "?", "#")):
            raise ValueError("Không lưu thông tin phiên trong địa chỉ.")
        version = dict(project_id=current.project_id, revision=current.revision) if current else {}
        record = Project(asset=profile, target=target_url.strip(), preset=selected_preset,
                         exclusions=excluded_paths_str, hosts=extra_allowed_hosts_str, **version)
        return registry.save(record)

    if st.button("Lưu thay đổi" if current else "Lưu dự án", type="primary"):
        try:
            saved = save_profile()
        except (ValueError, sqlite3.Error):
            st.error("Kiểm tra tên, URL cục bộ không chứa thông tin đăng nhập và phiên bản hồ sơ.")
        else:
            st.session_state.open_project = saved.project_id
            st.session_state.project_saved = f"Đã lưu {saved.label} · Phiên bản {saved.revision}"
            st.session_state.next_page = "Dự án"
            st.rerun()
    st.caption("Hồ sơ lưu trên máy. Không lưu Cookie hoặc Authorization vào hồ sơ.")
    if current:
        with st.expander("Liên kết báo cáo cũ"):
            st.caption("Chọn báo cáo chưa gán hoặc bỏ chọn để gỡ liên kết. Tệp gốc được giữ nguyên.")
            available = {k: name for k, (owner, name) in legacy.items() if owner in ("", current.project_id)}
            owned = {k for k in available if legacy[k][0] == current.project_id}
            if available:
                chosen = st.multiselect("Báo cáo đã lưu", list(available), default=sorted(owned),
                                        format_func=available.get, key=f"old_{pk}")
                if st.button("Cập nhật liên kết"):
                    try:
                        registry.save(current, attach=set(chosen)-owned, detach=owned-set(chosen))
                    except (ValueError, sqlite3.Error):
                        st.error("Không thể cập nhật. Hãy tải lại trang để kiểm tra liên kết.")
                    else:
                        st.session_state.open_project = current.project_id
                        st.session_state.project_saved = "Đã cập nhật lịch sử dự án."
                        st.session_state.next_page = "Dự án"
                        st.rerun()
            else:
                st.caption("Không có báo cáo cũ để liên kết.")
    st.divider()
    st.markdown("**Thêm case từ báo cáo quét**")
    with st.container():
        uploaded_files = st.file_uploader(
            "Báo cáo OWASP ZAP (.json)",
            type=["json"],
            accept_multiple_files=True, key=f"input_{pk}",
        )
        local_dir_input = st.text_input(
            "Hoặc nhập đường dẫn tệp hay thư mục",
            value="", key=f"path_{pk}",
        )

    st.markdown("**Ollama · Máy cá nhân hoặc Google Colab**")
    settings = PROJECT_OUTPUT / "ollama.local.txt"
    default_url = _ui_ollama_url(base_cfg.ollama.base_url, settings)
    st.markdown(f"URL mặc định `{default_url}`")
    raw_url = st.text_input("URL Ollama", value=default_url,
                            help="Khi Colab đổi đường dẫn, dán URL HTTPS mới rồi chọn Kiểm tra và lưu.")
    endpoint = ""
    try:
        endpoint = _ollama_endpoint(raw_url)
    except (ValueError, httpx.InvalidURL) as exc:
        st.warning(str(exc))
    if endpoint and httpx.URL(endpoint).host not in ("localhost", "127.0.0.1", "::1"):
        st.caption("Khi chạy đánh giá, dữ liệu trong yêu cầu AI sẽ được gửi tới máy chủ này. Chỉ dùng URL bạn tin cậy.")
    llm_model = st.text_input("Mô hình", value=base_cfg.ollama.model).strip()
    check, save = st.columns(2)
    disabled = not (endpoint and llm_model)
    check_clicked = check.button("Kiểm tra danh sách mô hình", disabled=disabled)
    env_override = bool(os.environ.get("OLLAMA_BASE_URL", "").strip())
    save_clicked = save.button("Kiểm tra và lưu", disabled=disabled or env_override)
    if env_override:
        st.caption("Biến môi trường OLLAMA_BASE_URL đang đặt URL mặc định.")
    if check_clicked or save_clicked:
        if _check_ollama(endpoint, [llm_model, base_cfg.ollama.embedding_model]) and save_clicked:
            try:
                settings.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=settings.parent,
                                                 delete=False) as tmp:
                    tmp.write(endpoint)
                Path(tmp.name).replace(settings)
                st.success("Đã lưu URL cho giao diện WebVA trên máy này.")
            except OSError:
                st.error("Không ghi được tệp cấu hình Ollama.")
    with st.expander("Lưu trữ và kiểm thử"):
        st.caption("Mỗi lần chạy có thư mục riêng trong output/projects theo mã dự án.")
        replay_cache_str = st.text_input("Tệp HTTP cũ (chỉ dùng khi chọn Bỏ qua phát lại HTTP)", key=f"cache_{pk}")
        concurrency = st.number_input(
            "Số luồng Ollama song song",
            min_value=1,
            max_value=4,
            value=max(1, min(4, int(base_cfg.ollama.concurrency))),
            step=1,
            help="Đặt 1 khi chạy Ollama CPU trên máy cá nhân; đặt 2 khi dùng GPU Colab.",
        )
        skip_replay = st.checkbox("Bỏ qua phát lại HTTP")
        skip_llm = st.checkbox("Kiểm thử không dùng mô hình")
        waf_dynamic = st.checkbox(
            "Kiểm chứng động luật WAF (cần Docker waf-sandbox)",
            value=bool(base_cfg.remediation.waf_dynamic_verification),
        )

    col_btn1, col_btn2 = st.columns([1, 1])
    run_clicked = col_btn1.button("Bắt đầu đánh giá", type="primary", width="stretch")

    with col_btn2:
        existing_json = st.file_uploader("Mở báo cáo cũ (results.json)", type=["json"], key=f"load_existing_json_{pk}")
        if existing_json is not None and st.button("Mở tệp đã tải lên"):
            try:
                loaded_report = WebVAReport.model_validate_json(existing_json.getvalue().decode("utf-8"))
                if current and loaded_report.summary.project_id != current.project_id:
                    st.error("Tệp không thuộc dự án này. Mở trong mục Tất cả dự án.")
                    return
                st.session_state["webva_report"] = loaded_report
                st.session_state.origin = "Tệp tải lên"
                st.session_state.pop("run_notice", None)
                st.session_state.next_page = "Tổng quan"
                st.rerun()
            except Exception as exc:
                st.error("Không thể đọc báo cáo. Kiểm tra cấu trúc tệp results.json.")

    if run_clicked:
        if not skip_llm and (not endpoint or not llm_model):
            st.warning("Kiểm tra URL và tên mô hình Ollama.")
            return
        if not asset_name.strip() or not target_url.strip() or not allowed_hosts_list:
            st.warning("Nhập tên hệ thống và URL cục bộ hợp lệ.")
            return
        input_paths: list[Path] = []
        tmp_dir_obj = None
        try:
            if uploaded_files:
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="webva_ui_")
                for uf in uploaded_files:
                    content = uf.getvalue()
                    relative = uploaded_log_name(Path(uf.name), content, PROJECT_OUTPUT.parent / "data" / "zap_logs")
                    dst = Path(tmp_dir_obj.name) / relative
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists():
                        st.error("Hai tệp có cùng tên. Hãy chọn tên khác nhau.")
                        return
                    dst.write_bytes(content)
                    input_paths.append(dst)
            elif local_dir_input.strip():
                input_paths.append(Path(local_dir_input.strip()))
            else:
                st.warning("Vui lòng tải lên tệp log ZAP hoặc nhập đường dẫn tệp cục bộ.")
                return

            cfg = active_cfg.model_copy(deep=True)
            cfg.target.auth_headers = {}
            cfg.target.target_base_url = target_url.strip()
            cfg.target.allowed_hosts = allowed_hosts_list
            cfg.target.excluded_paths = [p.strip() for p in excluded_paths_str.split(",") if p.strip()]
            if auth_header_val.strip():
                cfg.target.auth_headers["Authorization"] = auth_header_val.strip()
            else:
                cfg.target.auth_headers.pop("Authorization", None)
            cfg.target.cookies = {}
            if cookie_str.strip():
                for pair in cookie_str.split(";"):
                    if "=" in pair:
                        ck, cv = pair.split("=", 1)
                        cfg.target.cookies[ck.strip()] = cv.strip()

            cfg.asset_profile = profile
            cfg.ollama.base_url = endpoint or base_cfg.ollama.base_url
            cfg.ollama.model = llm_model or base_cfg.ollama.model
            cfg.ollama.concurrency = int(concurrency)
            cfg.remediation.waf_dynamic_verification = bool(waf_dynamic)

            prog_bar = st.progress(0.0)
            status_box = st.empty()

            def _ui_progress(step: int, total: int, message: str) -> None:
                prog_bar.progress(min(1.0, step / max(1, total)))
                status_box.info(message)

            saved = save_profile()
            run_folder = saved.folder(PROJECT_OUTPUT) / "runs" / uuid4().hex
            run_folder.mkdir(parents=True, exist_ok=False)
            (run_folder / "profile.json").write_text(saved.model_dump_json(indent=2), encoding="utf-8")
            pipeline = WebVAPipeline(cfg)
            report, artifacts = pipeline.run(
                scan_inputs=input_paths,
                output_dir=run_folder,
                project_id=saved.project_id,
                project_revision=saved.revision,
                registry_root=PROJECT_OUTPUT,
                granularity_mode="case_level",
                prompt_strategy="cev_prompt",
                replay_cache_path=replay_cache_str.strip() or None,
                skip_replay=skip_replay,
                skip_llm=skip_llm,
                progress_cb=_ui_progress,
            )
            json_path = Path(artifacts["json"]).resolve()
            extra_paths = list(st.session_state.get("extra_result_paths", []))
            if str(json_path) not in extra_paths:
                extra_paths.append(str(json_path))
            st.session_state["extra_result_paths"] = extra_paths
            st.session_state.open_project = saved.project_id
            st.session_state.just_completed = True
            st.session_state["webva_report"] = report
            st.session_state["webva_artifacts"] = {k: str(v) for k, v in artifacts.items()}
            st.session_state.origin = str(json_path.parent)
            if report.summary.total_verified_cases == 0 and report.summary.dropped_out_of_scope_count > 0:
                st.session_state["run_notice"] = (
                    f"Toàn bộ {report.summary.dropped_out_of_scope_count} case bị loại ngoài phạm vi (allowed_hosts). "
                    "Kiểm tra lại cổng của URL cục bộ hoặc điền thêm Allowed Hosts bổ sung khớp với tệp log quét."
                )
            else:
                st.session_state.pop("run_notice", None)
            st.session_state.next_page = "Tổng quan"
            st.rerun()
        except Exception as exc:
            st.error("Chưa hoàn tất đánh giá. Kiểm tra hồ sơ, tệp đầu vào và kết nối mô hình.")
        finally:
            if tmp_dir_obj is not None:
                tmp_dir_obj.cleanup()


def _render_tab_dashboard() -> None:

    report: WebVAReport | None = st.session_state.get("webva_report")
    if report is None:
        st.info("Chưa có báo cáo. Mở mục Dự án để thêm dữ liệu hoặc liên kết báo cáo cũ.")
        return

    s = report.summary
    diag = infer_report_diagnostics(report)
    t = diag["telemetry"]
    run_status = diag["run_status"]
    run_warnings = [w.replace("phán quyết", "kết luận") for w in diag["run_status_warnings"]]

    id_parts = [_stamp(s), s.llm_model, s.report_id]
    if s.run_id and s.run_id != s.report_id:
        id_parts.append(s.run_id)
    if s.dataset_id:
        id_parts.append(f"dataset={s.dataset_id}")
    id_parts.append(f"status={run_status}")
    st.caption(" · ".join(id_parts))
    if run_status == "FAILED":
        st.error("Trạng thái phiên chạy: FAILED — " + "; ".join(run_warnings))
    elif run_status == "COMPLETED_WITH_WARNINGS" and run_warnings:
        st.warning("COMPLETED_WITH_WARNINGS: " + " | ".join(run_warnings))
    if notice := st.session_state.get("run_notice"):
        st.warning(notice)

    _cards([("Tổng case", s.total_verified_cases), ("Dự đoán TP", s.tp_count),
            ("Cần rà soát", s.uncertain_count), ("Dự đoán FP", s.fp_count)])
    st.caption(
        f"Sau hậu kiểm: TP={s.tp_count}, FP={s.fp_count}, Uncertain={s.uncertain_count} "
        f"(Coverage={t.coverage * 100:.1f}%, Uncertain={t.uncertain_rate * 100:.1f}%) · "
        f"LLM ban đầu: TP={t.llm_tp_count}, FP={t.llm_fp_count}, Uncertain={t.llm_uncertain_count} · "
        f"Hậu kiểm đổi trạng thái: {t.post_check_override_count} ca ({t.post_check_override_rate * 100:.1f}%) · "
        f"Lỗi kỹ thuật Pha 3: {t.technical_error_count} · Bỏ qua LLM: {t.skipped_llm_count} · "
        f"Sai lệch mã HTTP gốc/Replay: {t.evidence_discrepancy_count}."
    )
    ssvc_order = ["Act", "Attend", "Track*", "Track", "Suppressed"]
    ordered_ssvc = {k: s.ssvc_distribution[k] for k in ssvc_order if k in s.ssvc_distribution}
    for k, v in s.ssvc_distribution.items():
        ordered_ssvc.setdefault(k, v)
    _bars("Ưu tiên xử lý · SSVC", ordered_ssvc, "#28b8ab")
    _bars("OWASP Top 10 · Case giữ lại", dict(sorted(s.owasp_distribution.items())), "#7796ee")
    with st.expander("Thông tin phiên chạy, truy vết phiên bản (Provenance) & thời gian từng pha"):
        st.text(f"Report: {s.report_id}   ·   Run: {s.run_id or s.report_id}   ·   Dataset: {s.dataset_id or 'N/A'}   ·   Ứng dụng: {s.asset_name}")
        st.text(redact_secrets(str(st.session_state.get("origin", ""))))
        st.write(f"{s.raw_alert_count} nhóm cảnh báo · {s.raw_case_count} case ban đầu · "
                 f"{s.dropped_out_of_scope_count} ngoài phạm vi · {s.dropped_excluded_path_count} bị loại theo đường dẫn · "
                 f"{s.informational_observations_count} quan sát thông tin")
        if s.timing:
            tm = s.timing
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Pha 1–2 (s)": tm.stage1_2_wall_sec,
                            "Pha 3 LLM Wall (s)": tm.stage3_wall_sec,
                            "Pha 4 Risk (s)": tm.stage4_wall_sec,
                            "Pha 5 Advisor Wall (s)": tm.stage5_wall_sec,
                            "Tổng End-to-End (s)": tm.end_to_end_wall_sec,
                            "Tổng LLM cộng dồn (s)": tm.total_llm_duration_sec,
                            "Từ checkpoint": tm.resumed_from_checkpoint,
                        }
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption(f"Báo cáo phiên bản cũ không tách thời gian từng pha (duration_sec={s.duration_sec}s; LLM sum={t.total_duration_ms / 1000.0:.1f}s).")
        if s.provenance:
            st.json(s.provenance.model_dump(), expanded=1)
        st.json(redact_secrets(s.model_dump_json()), expanded=0)
    diffs = [item.replay_diff for item in _all_findings(report)]
    present = [diff for diff in diffs if diff is not None]
    cached = sum(diff.from_cache for diff in present)
    missing = len(diffs) - len(present)
    errors = sum(any(snap.error or not snap.status_code
                     for snap in (diff.attack_snapshot, diff.baseline_snapshot))
                 for diff in present)
    st.markdown("**HTTP Replay · Bằng chứng trong báo cáo**")
    st.caption(f"{len(present)}/{len(diffs)} case có dữ liệu · {cached} dùng bộ nhớ đệm · "
               f"{missing} thiếu dữ liệu · {errors} lỗi hoặc thiếu mã HTTP")
    if cached:
        st.caption("Dữ liệu lưu trước đó có thể khác trạng thái ứng dụng hiện tại.")
    if missing or errors:
        st.warning("Có case thiếu bằng chứng đối chứng. Cần rà soát trước khi sử dụng kết quả.")
    with st.expander("Hiệu năng mô hình, độ phủ CAPEC/RAG & kiểm định WAF (Tĩnh vs Động)", expanded=True):
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Tokens (Prompt)",
            f"{t.total_prompt_eval_count:,}",
            delta=f"Eval: {t.total_eval_count:,}",
            delta_color="off",
        )
        m2.metric(
            "Tổng thời gian LLM",
            f"{t.total_duration_ms / 1000.0:.1f}s",
            delta=f"{t.total_llm_calls} lượt ({t.schema_retry_count} retry)",
            delta_color="off",
        )
        m3.metric(
            "Quote Verified",
            f"{t.evidence_quote_pass_rate * 100:.1f}%",
            delta=f"{t.post_check_override_count} hậu kiểm đổi",
            delta_color="off",
        )
        m4, m5 = st.columns(2)
        m4.metric(
            "Pha 5 CAPEC / RAG",
            f"CAPEC {t.advisor_capec_present_count}/{t.advisor_total_count} · RAG {t.advisor_rag_citations_present_count}/{t.advisor_total_count}",
        )
        dyn_lbl = f"{t.waf_dynamic_passed_count}/{t.waf_dynamic_tested_count}" if t.waf_dynamic_tested_count else "Chưa chạy"
        m5.metric(
            "WAF Kiểm định Tĩnh / Động",
            f"Tĩnh {t.waf_passed_count}/{t.waf_applicable_count} · Động: {dyn_lbl}",
        )
        if t.advisor_status_breakdown:
            status_text = " · ".join(f"{k}: {v}" for k, v in t.advisor_status_breakdown.items())
            st.caption(f"Phân bố trạng thái sinh Pha 5 Advisor: {status_text}")
        if t.cvss_vector_source_breakdown:
            cvss_src_txt = " · ".join(f"{k}: {v}" for k, v in t.cvss_vector_source_breakdown.items())
            st.caption(
                f"Nguồn vector CVSS (ước lượng vs scanner): {cvss_src_txt} · "
                f"Bằng chứng HTTP độc lập: {t.unique_evidence_hash_count} · "
                f"Body ZAP bị cắt >16KB: {t.truncated_raw_response_count} · "
                f"Reuse khác tiêu đề: {t.reuse_cross_title_count} · "
                f"RAG khớp CWE: {t.rag_cwe_aligned_cases} / khác CWE: {t.rag_cwe_mismatch_cases}"
            )
        if t.waf_applicable_count > 0 and t.waf_dynamic_tested_count == 0:
            st.caption("Lưu ý: WAF trong báo cáo này chưa kiểm định động trên sandbox và chưa triển khai thực tế (deployment=NOT_DEPLOYED).")

    with st.expander(f"Danh sách kết quả · {s.total_verified_cases} case", expanded=True):
        st.dataframe([{"Ưu tiên": x.risk.priority_rank,
                       "LLM": x.verdict.llm_verdict,
                       "Tin cậy LLM gốc": x.verdict.original_confidence or "Không rõ",
                       "Sau hậu kiểm": x.verdict.final_verdict,
                       "Tin cậy cuối": x.verdict.confidence,
                       "SSVC": x.risk.ssvc_decision, "CVSS": x.risk.cvss_env_score,
                       "Tiêu đề": redact_secrets(x.case.title), "Case ID": x.case.case_id,
                       "Evidence Hash": x.case.evidence_hash or "-",
                       "Trạng thái Pha 5": (x.remediation.generation_status or "legacy") if x.remediation else "-",
                       "Đường dẫn": redact_secrets(x.case.normalized_path)}
                      for x in _all_findings(report)], hide_index=True, width="stretch")
        st.caption("Mở Chi tiết case để xem bằng chứng, lập luận và đề xuất khắc phục.")

    if report.informational_observations:
        with st.expander(
            f"Quan sát bề mặt ứng dụng — Bộ lọc phạm vi Info không có CWE ({len(report.informational_observations)} mục)"
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Case ID": obs.case_id,
                            "Nguồn": f"{obs.source_tool}:{obs.rule_id}",
                            "Tiêu đề": redact_secrets(obs.title),
                            "Endpoint": f"{obs.method} {redact_secrets(obs.normalized_path)}",
                        }
                        for obs in report.informational_observations
                    ]
                ),
                width="stretch",
            )

    st.divider()
    st.markdown("**Tải xuống báo cáo 2 tầng (đã tự động che bí mật Authorization/Cookie)**")
    html_bytes, md_bytes, json_bytes = _build_download_bundle(s.report_id, s.generated_at, _download_input(report))

    d1, d2, d3 = st.columns(3)
    d1.download_button("Tải report.html", data=html_bytes, file_name=f"{s.report_id}.html", mime="text/html", width="stretch")
    d2.download_button("Tải report.md", data=md_bytes, file_name=f"{s.report_id}.md", mime="text/markdown", width="stretch")
    d3.download_button("Tải results.json", data=json_bytes, file_name=f"{s.report_id}.json", mime="application/json", width="stretch")


def _render_tab_case_inspector() -> None:

    report: WebVAReport | None = st.session_state.get("webva_report")
    if report is None:
        st.info("Chưa có báo cáo. Mở mục Dự án để thêm dữ liệu hoặc liên kết báo cáo cũ.")
        return

    st.subheader(report.summary.asset_name)
    all_items = _all_findings(report)
    if not all_items:
        st.warning("Báo cáo không chứa Case nào.")
        return

    f1, f2 = st.columns(2)
    def choices(column, label, options):
        return column.multiselect(label, options, placeholder="Tất cả",
                                  key=f"{report.summary.report_id}-{label}") or options

    verdict_filter = choices(f1, "Kết quả phân loại", ["TP", "Uncertain", "FP"])
    ssvc_filter = choices(f2, "Ưu tiên SSVC", ["Act", "Attend", "Track*", "Track", "Suppressed"])

    keyword = st.text_input("Tìm theo mã case, tiêu đề hoặc đường dẫn", key=f"case-{report.summary.report_id}").casefold().strip()
    filtered = [
        it
        for it in all_items
        if keyword in f"{it.case.case_id} {it.case.title} {it.case.normalized_path}".casefold()
        and it.verdict.final_verdict in verdict_filter
        and it.risk.ssvc_decision in ssvc_filter
    ]
    if not filtered:
        st.warning("Không có Case nào khớp bộ lọc.")
        return

    labels = [
        f"[#{it.risk.priority_rank}] [{it.verdict.final_verdict} | {it.risk.ssvc_decision}] "
        f"{redact_secrets(it.case.title)} — {it.case.method} {redact_secrets(it.case.normalized_path)} ({it.case.case_id})"
        for it in filtered
    ]
    selected_idx = st.selectbox("Chọn case", range(len(filtered)), format_func=lambda i: labels[i])
    item = filtered[selected_idx]

    _cards([("LLM ban đầu", item.verdict.llm_verdict), ("Sau hậu kiểm", item.verdict.final_verdict),
            ("SSVC", item.risk.ssvc_decision), ("CVSS Env", item.risk.cvss_env_score)])
    st.caption(
        f"Tin cậy LLM gốc · {item.verdict.original_confidence or 'Không rõ'}   /   "
        f"Tin cậy cuối · {item.verdict.confidence}   /   CVSS Base · {item.risk.cvss_base_score}   /   "
        f"Trích dẫn đúng · {'Có' if item.verdict.evidence_quote_verified else 'Không'}"
        + (f"   /   evidence_hash · {item.case.evidence_hash}" if item.case.evidence_hash else "")
    )
    if item.verdict.skipped_llm:
        st.info("Ca này chủ động bỏ qua suy luận LLM (--skip-llm), không phải lỗi kỹ thuật.")
    elif item.verdict.has_technical_error:
        st.error(f"Lỗi kỹ thuật Pha 3: {item.verdict.technical_error or item.verdict.evidence_quote_note}")
    if item.verdict.repair_verdict is not None:
        st.caption(f"LLM ban đầu {item.verdict.llm_verdict} → sau lượt sửa trích dẫn "
                   f"{item.verdict.repair_verdict} ({item.verdict.repair_confidence}) → cuối {item.verdict.final_verdict}.")
    elif item.verdict.llm_verdict != item.verdict.final_verdict:
        st.warning(
            f"Hậu kiểm đã chuyển trạng thái: LLM=`{item.verdict.llm_verdict}` → Final=`{item.verdict.final_verdict}`. "
            f"Lý do: {item.verdict.evidence_quote_note or 'Hậu kiểm bảo thủ.'}"
        )

    reuse_tag = f" | Tái sử dụng Fingerprint từ `{item.verdict.reused_from_case_id}`" if item.verdict.reused_from_case_id else ""
    pclass_tag = f" | **UPCEV Class:** `{item.verdict.proof_class}`" if item.verdict.proof_class else ""
    st.markdown(
        f"**Endpoint:** `{item.case.method} {redact_secrets(item.case.uri)}` | **Param:** `{item.case.param_name or 'N/A'}` | "
        f"**CWE:** `{item.case.primary_cwe or 'N/A'}` | **OWASP:** `{item.case.owasp_category or 'Unmapped'}`{pclass_tag}{reuse_tag}"
    )
    if item.verdict.evidence_quote:
        st.success(f"**Trích dẫn bằng chứng (`evidence_quote`):** `{redact_secrets(item.verdict.evidence_quote)}` — {item.verdict.evidence_quote_note}")
    st.markdown(f"**Lập luận thẩm định:** {redact_secrets(item.verdict.reasoning)}")

    st.markdown("### So sánh phản hồi HTTP trực tiếp (`R_atk` vs `R_base`)")
    if item.replay_diff is not None:
        rd = item.replay_diff
        if rd.evidence_source == "zap_original_passive":
            source = "Phản hồi gốc ZAP (Selective Passive)"
        elif rd.from_cache:
            source = "Bộ nhớ đệm HTTP Replay"
        else:
            source = "HTTP Replay trực tiếp"
        auth_tag = f" · auth={rd.replay_auth_context}" + (" · auth_gate_blocked=True" if rd.auth_gate_blocked else "")
        st.caption(f"{source} · {rd.replayed_at}{auth_tag}")
        if rd.auth_gate_blocked:
            st.warning("Phát hiện cổng chặn xác thực (401/chuyển hướng đăng nhập) khi phát lại ca có xác thực; hệ thống giữ bảo thủ ở trạng thái Uncertain.")
        timing_tag = f" | `elapsed_ms_delta={rd.elapsed_ms_delta:+.1f}ms`"
        if rd.timing_anomaly_confirmed:
            timing_tag += " | `timing_anomaly_confirmed=True`"
        st.caption(
            f"{rd.diff_summary} | `status_delta={rd.status_delta:+d}` | `length_delta={rd.length_delta:+d}B` | `raw_reflection={rd.raw_reflection}`{timing_tag}"
        )
        if rd.timing_anomaly_confirmed:
            samples_str = ", ".join(f"{x:+.0f}ms" for x in rd.timing_samples_delta_ms)
            st.info(f"Xác nhận trễ thời gian Blind SQLi (trung vị lặp lại 3 mẫu): [{samples_str}]")
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown(f"**R_atk — HTTP {rd.attack_snapshot.status_code}** (`{redact_secrets(rd.attack_snapshot.url)}`)")
            st.markdown(
                highlight_evidence_html(rd.context_window_atk or rd.attack_snapshot.cleaned_body, item.verdict.evidence_quote),
                unsafe_allow_html=True,
            )
        with right_col:
            st.markdown(f"**R_base — HTTP {rd.baseline_snapshot.status_code}** (`{redact_secrets(rd.baseline_snapshot.url)}`)")
            st.markdown(
                highlight_evidence_html(rd.context_window_base or rd.baseline_snapshot.cleaned_body, item.verdict.evidence_quote),
                unsafe_allow_html=True,
            )
    else:
        st.info("Chưa có dữ liệu HTTP Replay cho Case này.")

    with st.expander("Nguồn tham chiếu và cách tính điểm"):
        if report.summary.prompt_strategy != "cev_prompt" or report.summary.granularity_mode != "case_level":
            st.caption("Cấu hình đối chứng không chạy bước tư vấn RAG.")
        elif item.verdict.final_verdict != "TP":
            st.caption("Bước tư vấn chỉ áp dụng cho case được phân loại TP.")
        else:
            st.write("**CAPEC (LLM trích dẫn):**", ", ".join(item.verdict.capec_ids) or "Chưa có trích dẫn từ LLM")
            kb_capecs = list(getattr(item.remediation, "kb_mapped_capec_ids", []) or []) if item.remediation else []
            if kb_capecs:
                capec_src = getattr(item.remediation, "capec_source", "kb_graph_mapped")
                st.caption(f"CAPEC từ đồ thị tri thức KB (`{capec_src}`, tách riêng khỏi trích dẫn LLM): {', '.join(kb_capecs)}")
            st.write("**MITRE ATT&CK:**", ", ".join(t.technique_id for t in item.verdict.attack_techniques) or "Chưa có liên kết")
            citations = [f"{c.chunk_id} ({c.retrieval_score})" for c in item.verdict.validated_citations]
            st.write("**Nguồn RAG:**", ", ".join(citations) or "Báo cáo không có trích dẫn đã xác nhận.")
            if not item.verdict.capec_ids and not item.verdict.validated_citations:
                if item.remediation and item.remediation.fallback_used:
                    st.caption(
                        f"Lý do thiếu CAPEC/RAG: ca này dùng phương án dự phòng ({item.remediation.fallback_reason or 'không rõ nguyên nhân'})."
                    )
                elif report.summary.provenance is None:
                    st.caption(
                        "Báo cáo thiếu thông tin nguồn. Chưa xác định được nguyên nhân thiếu trích dẫn."
                    )
        if item.risk.cvss_trace:
            st.write("**CVSS Base:**", item.risk.cvss_trace.base_formula_summary)
            st.write("**CVSS Env:**", item.risk.cvss_trace.env_formula_summary)
            st.write("**Override Reasons:**", item.risk.cvss_trace.env_override_reasons)
        if item.risk.ssvc_trace:
            st.write("**SSVC Decision Rule:**", item.risk.ssvc_trace.decision_rule)

    if item.remediation is not None:
        gen_st = item.remediation.generation_status or "legacy"
        has_sum = bool((item.remediation.summary or "").strip())
        has_snip = bool((item.remediation.secure_code_or_config_snippet or "").strip())
        has_steps = any(bool(str(s or "").strip()) for s in (item.remediation.verification_steps or []))
        comp_st = (
            "complete"
            if (has_sum and has_snip and has_steps)
            else ("empty" if (not has_sum and not has_snip and not has_steps) else ("summary_only" if (has_sum and not has_snip and not has_steps) else "partial_content"))
        )
        st.markdown(f"### Đề xuất khắc phục (`{item.remediation.strategy}` · trạng thái sinh: `{gen_st}` · chất lượng nội dung: `{comp_st}`)")
        if item.remediation.fallback_used:
            st.warning(f"Đang dùng phương án dự phòng ({item.remediation.fallback_reason or 'không rõ lý do'}).")
        elif comp_st != "complete":
            st.warning(
                f"Trạng thái LLM/KB là `{gen_st}` nhưng nội dung khuyến nghị mới đạt mức `{comp_st}` "
                "(thiếu đoạn mã/cấu hình hoặc bước kiểm chứng đầy đủ)."
            )
        elif item.remediation.fallback_reason:
            st.caption(f"Ghi chú trạng thái sinh: `{item.remediation.fallback_reason}`")
        st.write(item.remediation.summary)
        if item.remediation.secure_code_or_config_snippet:
            snippet_lang = _infer_snippet_language(
                item.remediation.strategy, item.remediation.secure_code_or_config_snippet
            )
            st.code(item.remediation.secure_code_or_config_snippet, language=snippet_lang)
        if item.remediation.waf_validation.applicable:
            wv = item.remediation.waf_validation
            st.markdown("**Luật vá ảo ModSecurity WAF (5 trạng thái tách biệt):**")
            st.caption(
                f"advisor=`{item.remediation.generation_status or 'legacy'}` · "
                f"waf_static=`{wv.waf_static_status}` · waf_dynamic=`{wv.waf_dynamic_status}` · "
                f"crs_fallback=`{wv.crs_fallback_status}` · deployment=`{wv.deployment_status}`"
            )
            if wv.syntax_valid and wv.validated_secrule_text:
                st.caption(f"Kiểm định tĩnh: ĐẠT (Rule ID `{wv.allocated_rule_id}`) — {wv.deployment_warning}")
                st.code(wv.validated_secrule_text, language="apache")
                if wv.dynamic_test and wv.dynamic_test.tested:
                    dt = wv.dynamic_test
                    dyn_state = "Đạt" if dt.passed else "Chưa đạt"
                    st.caption(
                        f"Kiểm định động ModSecurity sandbox: {dyn_state} "
                        f"(tấn công: HTTP {dt.attack_status}, bình thường: HTTP {dt.benign_status})"
                        + (f" — {dt.error}" if dt.error else "")
                    )
                else:
                    st.caption("Kiểm định động ModSecurity sandbox: Chưa chạy trong phiên này (chưa xác minh chặn tấn công thực tế).")
            elif wv.syntax_valid and wv.waf_dynamic_status == "FAILED":
                st.warning(
                    f"Đạt kiểm định tĩnh nhưng CHƯA ĐẠT kiểm định động trên sandbox; khuyến nghị dự phòng OWASP CRS v4: `{wv.fallback_crs_category}`."
                )
            else:
                st.warning(
                    f"Không đạt kiểm định tĩnh ModSecurity; khuyến nghị bật nhóm luật OWASP CRS v4: `{wv.fallback_crs_category}`."
                )


    with st.expander("Toàn bộ dữ liệu case đã che thông tin xác thực"):
        st.json(_case_detail_json(item), expanded=1)


def _case_detail_json(item: VerifiedFinding) -> str:
    return redact_secrets(item.model_dump_json(exclude={"case": {"original_evidence_excerpt"}}))


def _download_input(report: WebVAReport) -> str:
    # Strip private slices before the cached function sees its arguments.
    exclude = {key: {"__all__": {"case": {"original_evidence_excerpt"}}}
               for key in ("verified_tp_findings", "uncertain_findings", "suppressed_fp_findings")}
    exclude["informational_observations"] = {"__all__": {"original_evidence_excerpt"}}
    return report.model_dump_json(exclude=exclude)


def _render_tab_evaluation(saved_jsons, scope) -> None:
    st.subheader("Chấm lại ngoại tuyến & Đối chiếu Ground Truth – LLM – Sau hậu kiểm")
    st.caption(
        "Nhập tệp Ground Truth (`ground_truth.csv` hoặc Blind Review CSV có cột `human_label`) để chấm lại trực tiếp trên báo cáo đã lưu — 0 lượt gọi LLM."
    )

    active_report: WebVAReport | None = st.session_state.get("webva_report")
    src_opts = ["Báo cáo đang mở"] + [
        p.relative_to(PROJECT_OUTPUT).as_posix() if p.is_relative_to(PROJECT_OUTPUT) else p.as_posix()
        for p in saved_jsons
    ]
    sel_src = st.selectbox("Chọn báo cáo cần đối chiếu", src_opts, key="offline_reeval_src")
    target_report: WebVAReport | None = active_report
    if sel_src != "Báo cáo đang mở":
        idx_sel = src_opts.index(sel_src) - 1
        try:
            p_sel = saved_jsons[idx_sel]
            target_report = _load_report_cached(str(p_sel), p_sel.stat().st_mtime_ns)
        except (OSError, ValueError):
            target_report = None

    mode_choice = st.radio(
        "Chế độ chấm điểm Ground Truth",
        [
            "Chính thức (OFFICIAL — chỉ tính APPROVED có người duyệt & căn cứ, khóa dataset_id + evidence_hash)",
            "Chấm thử (PREVIEW — cho phép nhãn nháp REVIEWED/PENDING hoặc báo cáo cũ, KHÔNG dùng công bố)",
        ],
        index=0,
        key="offline_eval_mode",
    )
    official = mode_choice.startswith("Chính thức")
    if official:
        st.caption(
            "Quy định 4 trạng thái duyệt: chỉ `APPROVED` (có đủ `human_reviewer` & `human_rationale`) được vào kết quả chính thức; "
            "`PENDING`, `REVIEWED`, `UNCERTAIN` đều bị loại khỏi điểm chính thức. Mọi lệch `dataset_id` hoặc `evidence_hash` đều bị chặn."
        )
    else:
        st.warning(
            "Chế độ CHẤM THỬ (PREVIEW): cho phép xem trước trên nhãn nháp hoặc báo cáo cũ; vẫn chặn lệch `dataset_id`/`evidence_hash` khi có định danh. Không dùng số liệu này để công bố."
        )
    saved_gt_csvs = sorted(
        {
            p.resolve()
            for root in _history_roots()
            if root.exists()
            for pat in ("*blind_review*.csv", "*ground_truth*.csv", "blind.csv")
            for p in root.rglob(pat)
            if scope == "*" or not p.is_relative_to(PROJECT_OUTPUT / "projects")
            or p.is_relative_to(PROJECT_OUTPUT / "projects" / scope)
        }
    )
    gt_col1, gt_col2 = st.columns([1, 1])
    with gt_col1:
        offline_gt_file = st.file_uploader(
            "Tải lên tệp Ground Truth / Blind Review CSV (`human_label` hoặc `ground_truth`)",
            type=["csv"],
            key="offline_gt_csv",
        )
    with gt_col2:
        saved_gt_opts = ["(Không chọn tệp sẵn)"] + [
            p.relative_to(PROJECT_OUTPUT).as_posix() if p.is_relative_to(PROJECT_OUTPUT) else p.as_posix()
            for p in saved_gt_csvs
        ]
        sel_saved_gt = st.selectbox(
            "Hoặc chọn tệp Blind Review / GT có sẵn trong output/",
            saved_gt_opts,
            index=0,
            key="offline_gt_saved_sel",
        )
        local_gt_path_str = st.text_input(
            "Hoặc nhập đường dẫn CSV cục bộ",
            value="",
            placeholder=r"vd: output\blind_review\dataset_blind_review.csv",
            key="offline_gt_local_path",
        ).strip()

    gt_source_bytes: bytes | None = None
    gt_source_error: str | None = None
    if offline_gt_file is not None:
        gt_source_bytes = offline_gt_file.getvalue()
    elif local_gt_path_str:
        cand_p = Path(local_gt_path_str)
        if not cand_p.is_file():
            cand_p = PROJECT_OUTPUT.parent / local_gt_path_str
        if cand_p.is_file() and cand_p.suffix.lower() == ".csv":
            gt_source_bytes = cand_p.read_bytes()
        else:
            gt_source_error = f"Không tìm thấy tệp CSV hợp lệ tại đường dẫn: {local_gt_path_str}"
    elif sel_saved_gt != "(Không chọn tệp sẵn)":
        idx_gt = saved_gt_opts.index(sel_saved_gt) - 1
        gt_source_bytes = saved_gt_csvs[idx_gt].read_bytes()

    if gt_source_error:
        st.error(gt_source_error)
    elif gt_source_bytes is not None and target_report is not None:
        with tempfile.TemporaryDirectory(prefix="webva_offline_gt_") as tmp_gt_dir:
            tmp_gt_path = Path(tmp_gt_dir) / "gt.csv"
            tmp_gt_path.write_bytes(gt_source_bytes)
            try:
                with tmp_gt_path.open(encoding="utf-8-sig", newline="") as fh:
                    datasets = sorted({(r.get("dataset_id") or r.get("dataset") or "").strip()
                                       for r in csv.DictReader(fh)} - {""})
                choice = None
                if len(datasets) > 1:
                    default = target_report.summary.dataset_id
                    ds_opts = ["(Không lọc — giữ toàn bộ CSV để kiểm tra lệch dataset)", *datasets]
                    ds_idx = ds_opts.index(default) if default in ds_opts else 1
                    picked = st.selectbox("Bộ dữ liệu trong CSV", ds_opts, index=ds_idx, key="offline_gt_ds_pick")
                    choice = None if picked.startswith("(Không lọc") else picked
                gt_loaded = load_ground_truth_flexible(tmp_gt_path, dataset=choice)
                st.caption(
                    f"Cột nhãn: `{gt_loaded.label_column}` · Dòng đọc: {gt_loaded.total_rows_considered} · "
                    f"TP/FP hợp lệ: {len(gt_loaded.tp_fp_labels)} · Uncertain GT: {len(gt_loaded.uncertain_ids)} · "
                    f"Informational GT: {len(gt_loaded.informational_ids)} · Chưa gán nhãn: {gt_loaded.unlabeled_count}"
                    + (f" · Trạng thái duyệt: {gt_loaded.review_status_breakdown}" if gt_loaded.review_status_breakdown else "")
                )

                def _render_audit_metrics(aud: dict) -> None:
                    r1 = st.columns(3)
                    r1[0].metric("AI Coverage", f"{aud['ai_coverage'] * 100:.1f}%", help=f"{aud['decided']}/{aud['total']} case AI có kết luận TP/FP")
                    r1[1].metric("Ground Truth Coverage", f"{aud['gt_coverage'] * 100:.1f}%", help=f"{aud['approved']}/{aud['total']} case có nhãn APPROVED hợp lệ")
                    r1[2].metric("Evaluation Coverage", f"{aud['evaluation_coverage'] * 100:.1f}%", help=f"{aud['evaluated']}/{aud['total']} case được đưa vào phép tính điểm ({aud['mode']})")
                    r2 = st.columns(4)
                    r2[0].metric("Dataset mismatch", aud["dataset_mismatch"])
                    r2[1].metric("Evidence mismatch", aud["evidence_mismatch"])
                    r2[2].metric("Unmatched cases", aud["unmatched_cases"])
                    r2[3].metric("Pending labels", aud["pending_labels"])
                    st.caption(
                        f"Phân bổ trạng thái duyệt khớp phạm vi: APPROVED={aud['approved']} · "
                        f"REVIEWED={aud['reviewed_labels']} · PENDING={aud['pending_labels']} · "
                        f"UNCERTAIN={aud['uncertain_status_labels']} · Chưa có nhãn trong báo cáo={aud['unlabeled_in_report']}"
                    )

                reeval = evaluate_report_against_ground_truth(target_report, gt_loaded.tp_fp_labels, official=official)
                audit = reeval.audit
                _render_audit_metrics(audit)
                if audit["evaluated"] < audit["total"] or audit["unmatched_cases"]:
                    st.warning(
                        f"Đang chấm trên {audit['evaluated']}/{audit['total']} case khớp. "
                        f"Unmatched: {audit['unmatched_cases']} · Pending: {audit['pending_labels']} · "
                        f"Reviewed: {audit['reviewed_labels']} · Uncertain status: {audit['uncertain_status_labels']}."
                    )
                st.caption(
                    f"Khớp {reeval.matched_labeled_count}/{reeval.total_report_cases} case của báo cáo "
                    f"({reeval.unlabeled_in_report_count} case chưa có nhãn, "
                    f"{reeval.post_check_changed_in_matched} case trong tập khớp bị hậu kiểm đổi trạng thái)."
                )

                def _fmt_pct(val: float | None) -> str:
                    return f"{val * 100:.2f}%" if val is not None else "N/A"

                def _fmt_f4(val: float | None) -> str:
                    return f"{val:.4f}" if val is not None else "N/A"

                stage_rows = []
                for m in (reeval.metrics_before_post_check, reeval.metrics_after_post_check):
                    stage_rows.append(
                        {
                            "Giai đoạn": m.config_name,
                            "Khớp": m.total_cases,
                            "TP": m.tp,
                            "FP": m.fp,
                            "TN": m.tn,
                            "FN": m.fn,
                            "FRR": _fmt_pct(m.frr),
                            "TP-Loss": _fmt_pct(m.tp_loss),
                            "TPR (Recall)": _fmt_pct(m.tpr),
                            "Precision": _fmt_pct(m.precision),
                            "Filtering F1": _fmt_f4(m.f1),
                            "Decided F1": _fmt_f4(m.decided_f1),
                            "Coverage": _fmt_pct(m.coverage),
                            "Uncertain": _fmt_pct(m.uncertain_rate),
                            "Correct Decisions / Total": f"{m.correct_decisions_count}/{m.total_cases} ({_fmt_pct(m.correct_decisions_rate)})",
                        }
                    )
                st.markdown("**Chỉ số Trước hậu kiểm (LLM) vs Sau hậu kiểm (Final)**")
                st.dataframe(pd.DataFrame(stage_rows), hide_index=True, width="stretch")

                rates = reeval.audit.get("upcev_rates", {})
                pc = reeval.audit.get("post_check_impact", {})
                rb = reeval.audit.get("reuse_error_breakdown", {})
                conf_bd = reeval.audit.get("confidence_error_breakdown", {})
                miss_conf_cnt = int(reeval.audit.get("missing_llm_confidence_count", 0) or 0)
                st.markdown("**Chỉ số Kiểm toán UPCEV (Độ tin cậy gốc, Hậu kiểm, Tái sử dụng & Sai lệch nguồn)**")
                u1, u2, u3, u4 = st.columns(4)
                u1.metric("High Confidence Error Rate", _fmt_pct(rates.get("high_confidence_error_rate")))
                u2.metric("Quote Verification Rate", _fmt_pct(rates.get("quote_verification_rate")))
                u3.metric("Verified Quote Error Rate", _fmt_pct(rates.get("verified_quote_error_rate")))
                u4.metric("Post-Check Override Rate", _fmt_pct(rates.get("post_check_override_rate")))
                st.caption(
                    f"Tác động hậu kiểm: ngăn sai (Sai→Uncertain)={pc.get('changed_wrong_to_uncertain', 0)} · "
                    f"hạ nhầm (Đúng→Uncertain)={pc.get('changed_right_to_uncertain', 0)} · "
                    f"Suy luận độc lập={rb.get('independent_inference_count', 0)} / Tái sử dụng={rb.get('reused_count', 0)} "
                    f"(Lỗi LLM gốc={rb.get('root_llm_errors', 0)}, Lỗi lan truyền={rb.get('propagated_reuse_llm_errors', 0)}) · "
                    f"Evidence Discrepancy={_fmt_pct(rates.get('evidence_discrepancy_rate'))} · "
                    f"Lỗi kỹ thuật={rates.get('technical_error_count', 0)} · Bỏ qua LLM={rates.get('skipped_llm_count', 0)}."
                )
                conf_rows = []
                for tier in ("High", "Medium", "Low"):
                    bucket = conf_bd.get(tier, {})
                    conf_rows.append(
                        {
                            "Độ tin cậy LLM gốc": tier,
                            "Tổng ca": bucket.get("total", 0),
                            "Số ca LLM sai": bucket.get("llm_errors", 0),
                            "Tỷ lệ sai": _fmt_pct(bucket.get("error_rate")),
                        }
                    )
                if miss_conf_cnt:
                    miss_errs = sum(r.llm_outcome == "Sai" for r in reeval.comparison_rows if r.llm_confidence is None)
                    conf_rows.append(
                        {
                            "Độ tin cậy LLM gốc": "Không rõ (mất dữ liệu gốc)",
                            "Tổng ca": miss_conf_cnt,
                            "Số ca LLM sai": miss_errs,
                            "Tỷ lệ sai": _fmt_pct(miss_errs / miss_conf_cnt),
                        }
                    )
                st.dataframe(pd.DataFrame(conf_rows), hide_index=True, width="stretch")

                mixed_sum = reeval.audit.get("mixed_alert_summary", {})
                if mixed_sum.get("total_mixed_groups", 0) > 0:
                    st.markdown(
                        f"**Đánh giá nhóm cảnh báo hỗn hợp Mixed Alert ({mixed_sum['total_mixed_groups']} nhóm / {mixed_sum['total_mixed_cases']} case)**"
                    )
                    m_rows = []
                    for stage_lbl, key in (
                        ("Trước hậu kiểm (LLM)", "before_post_check"),
                        ("Sau hậu kiểm (Final)", "after_post_check"),
                    ):
                        ms = mixed_sum[key]
                        m_rows.append(
                            {
                                "Giai đoạn": stage_lbl,
                                "Instance Accuracy": f"{_fmt_pct(ms['instance_accuracy'])} ({ms['correct_cases']}/{ms['total_mixed_cases']})",
                                "Exact Group Accuracy": f"{_fmt_pct(ms['exact_group_accuracy'])} ({ms['exact_groups']}/{ms['total_mixed_groups']})",
                                "Tách đúng ≥1 TP & ≥1 FP": f"{ms['both_tp_fp_correct_groups']}/{ms['total_mixed_groups']}",
                                "Xuất hiện cả TP & FP": f"{ms['both_tp_fp_predicted_groups']}/{ms['total_mixed_groups']}",
                                "Group Coverage": _fmt_pct(ms["group_coverage"]),
                            }
                        )
                    st.dataframe(pd.DataFrame(m_rows), hide_index=True, width="stretch")

                quality = reeval.audit.get("phase3_quality")
                if quality:
                    with st.expander(f"Pha 3 · {quality['review_count']} ca cần rà soát"):
                        st.caption("Chỉ tính ca đối chiếu được nhãn. Tách riêng ca lỗi và chờ duyệt.")
                        st.dataframe(pd.DataFrame([
                            {"Giai đoạn": label, "Quyết định High": stats["decided"],
                             "Sai": stats["errors"], "Tái sử dụng": stats["reused"]}
                            for label, stats in (("Ban đầu", quality["llm_high"]),
                                                 ("Sau hậu kiểm", quality["final_high"]))
                        ]), hide_index=True)
                        st.write(f"Có nhật ký từng lượt gọi ở {quality['attempts_available']}/{quality['cases']} ca.")
                        st.caption("Khớp trích dẫn chưa xác nhận bằng chứng đủ cho kết luận.")
                cons_aud = reeval.audit.get("consistency_audit", {})
                if cons_aud.get("conflicts"):
                    st.markdown(
                        f"**Kiểm toán Tính nhất quán giữa các mẫu tương đồng (chỉ đọc — {cons_aud.get('conflicting_llm_groups', 0)} nhóm có xung đột LLM)**"
                    )
                    st.caption(cons_aud.get("note", ""))
                    c_rows = [
                        {
                            "Rule": g["rule_id"],
                            "Tiêu đề": g["title"],
                            "Media Type": g["media_type"],
                            "HTTP": g["status_code"],
                            "Số ca": g["case_count"],
                            "Phân bố LLM": str(g["llm_verdict_distribution"]),
                            "Phân bố Final": str(g["final_verdict_distribution"]),
                        }
                        for g in cons_aud["conflicts"]
                    ]
                    st.dataframe(pd.DataFrame(c_rows), hide_index=True, width="stretch")

                outcome_filter = st.multiselect(
                    "Lọc bảng đối chiếu từng Case",
                    ["Đúng", "Sai", "Chờ duyệt"],
                    default=["Đúng", "Sai", "Chờ duyệt"],
                    key="offline_outcome_filter",
                )
                only_changed = st.checkbox("Chỉ hiện các case bị hậu kiểm đổi trạng thái", key="offline_only_changed")
                diag = reeval.audit["matched_diagnostics"]
                st.markdown("**Rà soát hồ sơ Pha 3 trước đối chiếu nhãn tay**")
                st.write(" · ".join(f"{name} ({count})" for name, count in reeval.audit["reasoning_review_all"].items()))
                st.caption("Thống kê toàn báo cáo, kể cả ca chưa có nhãn. Trích dẫn khớp chưa xác nhận lập luận đúng.")
                st.caption(
                    f'{diag["http_status_changed"]}/{diag["http_comparable"]} ca so sánh được có mã HTTP thay đổi '
                    f'({_fmt_pct(rates.get("evidence_discrepancy_rate"))}). '
                    f'{diag["high_confidence_llm_errors"]} ca LLM sai dù tự đánh giá độ tin cậy gốc High '
                    f'({_fmt_pct(rates.get("high_confidence_error_rate"))}). '
                    f'{diag["verified_quote_llm_errors"]} ca LLM sai dù trích dẫn khớp '
                    f'({_fmt_pct(rates.get("verified_quote_error_rate"))}). '
                    'Các nhóm có thể trùng nhau. Mã HTTP giống nhau chưa xác nhận nội dung giống nhau.'
                )
                comp_df = pd.DataFrame(
                    [
                        {
                            "Dataset": r.dataset_id,
                            "Case ID": r.case_id,
                            "Evidence Hash": r.evidence_hash or "-",
                            "Trích dẫn khớp": r.quote_verified,
                            "Độ tin cậy LLM gốc": r.llm_confidence or "Không rõ",
                            "Độ tin cậy sau hậu kiểm": r.final_confidence or r.confidence,
                            "Nguồn bằng chứng": r.evidence_source,
                            "HTTP gốc": str(r.original_http_status or "—"),
                            "HTTP Replay": str(r.replay_http_status or "—"),
                            "Mã HTTP thay đổi": {True: "Có", False: "Không", None: "Chưa đối chiếu"}[r.http_status_changed],
                            "Token vào pha 3": r.verifier_input_tokens,
                            "Token ra pha 3": r.verifier_output_tokens,
                            "Token vào pha 5": r.advisor_input_tokens,
                            "Token ra pha 5": r.advisor_output_tokens,
                            "Rule": r.rule_id,
                            "Tiêu đề": redact_secrets(r.title),
                            "Ground Truth": r.ground_truth,
                            "Căn cứ gán tay": r.human_rationale,
                            "Giải thích của mô hình": r.model_reasoning,
                            "Rà soát Pha 3": r.reasoning_review,
                            "Điểm cần xem lại": r.reasoning_flags,
                            "Ghi chú đối chiếu": r.review_note,
                            "LLM": r.llm_verdict,
                            "Sau hậu kiểm": r.final_verdict,
                            "Hậu kiểm đổi": "Có" if r.post_check_changed else "Không",
                            "Kết quả": r.final_outcome,
                            "Kết quả LLM": r.llm_outcome,
                            "Lý do đổi": redact_secrets(r.override_reason),
                        }
                        for r in reeval.comparison_rows
                        if r.final_outcome in outcome_filter and (not only_changed or r.post_check_changed)
                    ]
                )
                st.markdown("**Đối chiếu nhãn tay, dự đoán ban đầu và kết quả sau hậu kiểm**")
                st.caption("Ghi chú chỉ phục vụ rà soát. Điểm vẫn tính theo nhãn trong CSV đã chọn.")
                st.dataframe(comp_df, hide_index=True, width="stretch")
                if not comp_df.empty:
                    st.download_button(
                        "Tải bảng đối chiếu (.csv)",
                        data=comp_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"{target_report.summary.report_id}_{audit['mode']}_gt_comparison.csv",
                        mime="text/csv",
                    )
            except (csv.Error, UnicodeError):
                st.error("Không đọc được CSV. Hãy lưu tệp ở dạng UTF-8.")
            except ReviewScopeError as exc:
                st.error(f"Đã chặn chấm điểm để bảo vệ toàn vẹn dữ liệu: {exc}")
                if exc.audit:
                    r1 = st.columns(3)
                    r1[0].metric("AI Coverage", f"{exc.audit['ai_coverage'] * 100:.1f}%")
                    r1[1].metric("Ground Truth Coverage", f"{exc.audit['gt_coverage'] * 100:.1f}%")
                    r1[2].metric("Evaluation Coverage", f"{exc.audit['evaluation_coverage'] * 100:.1f}%")
                    r2 = st.columns(4)
                    r2[0].metric("Dataset mismatch", exc.audit["dataset_mismatch"])
                    r2[1].metric("Evidence mismatch", exc.audit["evidence_mismatch"])
                    r2[2].metric("Unmatched cases", exc.audit["unmatched_cases"])
                    r2[3].metric("Pending labels", exc.audit["pending_labels"])
            except ValueError as exc:
                st.error(str(exc))
    elif gt_source_bytes is not None:
        st.warning("Chưa có báo cáo nào được chọn để đối chiếu.")

    st.divider()
    st.subheader("So sánh các cấu hình đối chứng")
    metric_root = PROJECT_OUTPUT if scope == "*" else PROJECT_OUTPUT / "projects" / scope
    tables = sorted(metric_root.rglob("eval_metrics.csv"))
    if tables:
        table = st.selectbox("Bảng kết quả đã lưu", tables, format_func=lambda p: p.relative_to(PROJECT_OUTPUT).as_posix())
        try:
            metrics = pd.read_csv(table)
            if {"config_name", "precision", "tpr", "f1", "frr", "tp_loss"} <= set(metrics):
                compact = metrics[["config_name", "precision", "tpr", "f1", "frr", "tp_loss"]].copy()
                compact.columns = ["Cấu hình", "Precision", "Recall", "F1", "FRR", "TP-Loss"]
                for col in compact.columns[1:]:
                    compact[col] = compact[col].map(lambda v: "N/A" if pd.isna(v) else f"{float(v):.2%}")
                st.dataframe(compact, hide_index=True, width="stretch")
                st.caption("FRR đo tỷ lệ loại đúng cảnh báo giả. TP-Loss đo tỷ lệ bỏ sót cảnh báo thật. "
                           "Case chưa chắc chắn được giữ lại để rà soát.")
            with st.expander("Toàn bộ chỉ số và số lượng dự đoán"):
                st.dataframe(metrics, hide_index=True, width="stretch")
            mixed = table.with_name("mixed_groups_comparison.csv")
            if mixed.is_file():
                with st.expander("Đối chiếu nhóm cảnh báo hỗn hợp"):
                    st.dataframe(pd.read_csv(mixed), hide_index=True, width="stretch")
            plot = table.with_name("frr_tpr_tradeoff.png")
            if plot.is_file():
                with st.expander("Biểu đồ đánh đổi FRR – TPR"):
                    st.image(plot.read_bytes(), caption="Biểu đồ đánh đổi FRR – TPR giữa 4 cấu hình", width="content")
            st.caption("Bảng tổng hợp theo bộ thực nghiệm, độc lập với báo cáo đang mở.")
        except (OSError, ValueError):
            st.warning("Không đọc được bảng kết quả.")
    st.divider()
    st.markdown("**Đánh giá bộ dữ liệu mới**")
    st.caption(
        "4 cấu hình chuẩn: `DAST thô`, `Alert-Level`, `Case-Level Baseline`, `Case-Level + CEV-Prompt` — Công thức (1.10)–(1.12) Chương 1."
    )

    gt_file = st.file_uploader("Tải lên tệp nhãn chuẩn `ground_truth.csv`", type=["csv"], key="eval_gt")
    c1, c2, c3 = st.columns(3)
    f_alert = c1.file_uploader("Cấu hình 2: Alert-Level (`results.json`)", type=["json"], key="eval_alert")
    f_case_base = c2.file_uploader("Cấu hình 3: Case-Level Baseline (`results.json`)", type=["json"], key="eval_base")
    f_case_cev = c3.file_uploader("Cấu hình 4: Case-Level + CEV-Prompt (`results.json`)", type=["json"], key="eval_cev")

    if st.button("Tính chỉ số FRR / TP-Loss / TPR / F1 & So sánh các nhóm Alert hỗn hợp", type="primary"):
        if gt_file is None:
            st.warning("Vui lòng tải lên tệp `ground_truth.csv`.")
            return
        with tempfile.TemporaryDirectory(prefix="webva_eval_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            gt_path = tmp_path / "ground_truth.csv"
            gt_path.write_bytes(gt_file.getvalue())
            try:
                approved_labels = load_ground_truth_flexible(gt_path).tp_fp_labels
            except ValueError as exc:
                st.error(str(exc))
                return

            config_runs: dict[str, dict[str, str]] = {}
            info_ids: set[str] = set()
            eval_datasets: set[str] = set()
            for label, up_file in [
                ("Alert-Level", f_alert),
                ("Case-Level Baseline", f_case_base),
                ("Case-Level + CEV-Prompt", f_case_cev),
            ]:
                if up_file is not None:
                    try:
                        rep = WebVAReport.model_validate_json(up_file.getvalue())
                        if scope not in ("*", "-", "+") and rep.summary.project_id != scope:
                            raise ValueError("Khác dự án.")
                        if rep.summary.dataset_id:
                            eval_datasets.add(rep.summary.dataset_id)
                        if len(eval_datasets) > 1:
                            raise ValueError("Các báo cáo thuộc nhiều dataset khác nhau.")
                        gt_map, counts = checked_report_labels(rep, approved_labels)
                        if counts["unmatched"]:
                            raise ValueError("Có nhãn ngoài tập.")
                        preds = extract_predictions_from_report(rep)
                        current_info = extract_informational_ids_from_report(rep)
                        if config_runs and current_info != info_ids:
                            raise ValueError("Các báo cáo không cùng tập case thông tin.")
                        if not preds or set(preds) != set(gt_map) - current_info:
                            raise ValueError("Danh sách case cần đánh giá không khớp tệp nhãn.")
                        info_ids = current_info
                        config_runs[label] = preds
                    except ValueError:
                        st.error(f"{label} không hợp lệ. Kiểm tra JSON, mã case và phạm vi tính điểm.")
                        return
            if not config_runs:
                st.warning("Chọn ít nhất một báo cáo để đối chiếu.")
                return

            eval_report = evaluate_configurations(
                ground_truth=gt_map,
                config_runs=config_runs,
                output_dir=tmp_path / "out",
                ground_truth_path=str(gt_path),
                dataset_id=next(iter(eval_datasets), ""),
                excluded_informational_ids=sorted(info_ids),
                full_ground_truth=gt_map,
            )

            rows: list[dict[str, Any]] = []
            for m in eval_report.configs:
                rows.append(
                    {
                        "Cấu hình": m.config_name,
                        "Tổng Case": m.total_cases,
                        "TP": m.tp,
                        "FP": m.fp,
                        "TN": m.tn,
                        "FN": m.fn,
                        "FRR (%)": round(m.frr * 100.0, 2) if m.frr is not None else "N/A",
                        "TP-Loss (%)": round(m.tp_loss * 100.0, 2) if m.tp_loss is not None else "N/A",
                        "TPR (%)": round(m.tpr * 100.0, 2) if m.tpr is not None else "N/A",
                        "Precision (%)": round(m.precision * 100.0, 2) if m.precision is not None else "N/A",
                        "F1-score": m.f1 if m.f1 is not None else "N/A",
                        "Coverage (%)": round(m.coverage * 100.0, 2),
                        "Uncertain (%)": round(m.uncertain_rate * 100.0, 2),
                        "Decided F1": m.decided_f1 if m.decided_f1 is not None else "N/A",
                    }
                )
            st.markdown("**Bảng tổng hợp 4 cấu hình đối chứng**")
            st.dataframe(pd.DataFrame(rows), width="stretch")

            if eval_report.mixed_groups_csv_path and Path(eval_report.mixed_groups_csv_path).exists():
                st.markdown("**Bảng đối chiếu trực diện các nhóm Alert hỗn hợp (`TP + FP`)**")
                df_mixed = pd.read_csv(eval_report.mixed_groups_csv_path)
                st.dataframe(df_mixed, width="stretch")

            if eval_report.plot_path and Path(eval_report.plot_path).exists():
                png_bytes = Path(eval_report.plot_path).read_bytes()
                csv_bytes = (tmp_path / "out" / "eval_metrics.csv").read_bytes()
                st.image(png_bytes, caption="Biểu đồ đánh đổi FRR – TPR giữa 4 cấu hình", width="content")
                dc1, dc2 = st.columns(2)
                dc1.download_button("Tải frr_tpr_tradeoff.png", data=png_bytes, file_name="frr_tpr_tradeoff.png", mime="image/png")
                dc2.download_button("Tải eval_metrics.csv", data=csv_bytes, file_name="eval_metrics.csv", mime="text/csv")


PROJECT_OUTPUT = Path(os.environ.get("WEBVA_PROJECT_HOME") or Path(__file__).resolve().parents[3] / "output").resolve()


def _stamp(s):
    try:
        return datetime.fromisoformat(s.generated_at.replace("Z", "+00:00")).astimezone().strftime("%d/%m/%Y · %H:%M")
    except ValueError:
        return s.generated_at


def _cards(items):
    colors = ["#7196ff", "#28b8ab", "#e6ad47", "#a08adb"]
    cards = "".join(f'<div style="--accent:{color}">{html.escape(label)}<b>{html.escape(str(value))}</b></div>'
                    for (label, value), color in zip(items, colors))
    st.html(f'<div class="scores">{cards}</div>')


@st.cache_data(show_spinner=False)
def _load_report_cached(path_str: str, mtime_ns: int) -> WebVAReport:
    _ = mtime_ns
    return WebVAReport.model_validate_json(Path(path_str).read_bytes())


@st.cache_data(max_entries=8, show_spinner=False)
def _build_download_bundle(report_id: str, generated_at: str, report_json: str) -> tuple[bytes, bytes, bytes]:
    """Render downloads with the private-excerpt export policy."""
    _ = (report_id, generated_at)
    report = WebVAReport.model_validate_json(report_json)
    with tempfile.TemporaryDirectory(prefix="webva_dl_") as tmp_dl:
        bundle = export_report_bundle(report, tmp_dl)
        return (
            bundle["html"].read_bytes(),
            bundle["md"].read_bytes(),
            bundle["json"].read_bytes(),
        )


def _bars(title, counts, color):
    if not counts:
        return
    peak = max(1, *counts.values())
    rows = "".join(f'<div><span>{html.escape(str(k))}</span><i><em style="width:{100*v/peak}%;background:{color}"></em></i><b>{v}</b></div>'
                   for k, v in counts.items())
    st.html(f'<section class="bars"><strong>{html.escape(str(title))}</strong>{rows}</section>')


@st.cache_data(show_spinner=False)
def _history_digest(path, mtime_ns, size):
    return file_digest(path)


def _is_archive_copy_path(path: Path) -> bool:
    """Return True if path is an immutable per-run archive copy (`runs_archive/<run_id>/results.json` or `projects/<pid>/runs/<uuid>/results.json`)."""
    parts = path.parts
    return "runs_archive" in parts or ("projects" in parts and "runs" in parts)


def _history_roots():
    roots = {PROJECT_OUTPUT}
    if not os.getenv("WEBVA_PROJECT_HOME"):
        roots.add(Path("output").resolve())
    return roots


def _refresh_history():
    """Invalidate before the Streamlit rerun reads any history files."""
    _load_report_cached.clear()
    _history_digest.clear()
    for key in ("webva_report", "webva_artifacts", "origin", "run_notice"):
        st.session_state.pop(key, None)


def _history(scope, projects, links, registered_runs=()):
    raw_paths = {p.resolve() for root in _history_roots() if root.exists() for p in root.rglob("results.json")}
    reg_by_run_id: dict[str, dict[str, Any]] = {}
    reg_by_digest: dict[str, dict[str, Any]] = {}
    reg_by_path: dict[Path, dict[str, Any]] = {}
    for reg_row in registered_runs or ():
        rid = str(reg_row.get("run_id") or "").strip()
        rdig = str(reg_row.get("report_digest") or "").strip()
        rp_str = str(reg_row.get("report_path") or "").strip()
        if rid and rid not in reg_by_run_id:
            reg_by_run_id[rid] = dict(reg_row)
        if rdig and rdig not in reg_by_digest:
            reg_by_digest[rdig] = dict(reg_row)
        if rp_str:
            rp = Path(rp_str)
            if rp.is_file():
                rp_res = rp.resolve()
                raw_paths.add(rp_res)
                reg_by_path.setdefault(rp_res, dict(reg_row))
    for extra in st.session_state.get("extra_result_paths", []):
        ep = Path(extra)
        if ep.is_file():
            raw_paths.add(ep.resolve())

    # Prefer registered & immutable per-run archive paths over mutable latest-pointer files, and deduplicate by run identity
    ordered_paths = sorted(
        raw_paths,
        key=lambda p: (
            0 if p in reg_by_path else (1 if _is_archive_copy_path(p) else 2),
            str(p),
        ),
    )
    runs = []
    legacy = {}
    owners = {}
    revisions_by_path: dict[Path, int] = {}
    seen_identities: set[str] = set()
    for path in ordered_paths:
        try:
            stat = path.stat()
            report = _load_report_cached(str(path), stat.st_mtime_ns)
            digest = _history_digest(str(path), stat.st_mtime_ns, stat.st_size)
            run_id_val = (report.summary.run_id or "").strip()
            reg_match = (
                reg_by_path.get(path)
                or (reg_by_run_id.get(run_id_val) if run_id_val else None)
                or reg_by_digest.get(digest)
            )
            # Deduplicate identical run bundles (e.g. latest pointer vs runs_archive/<run_id>/results.json)
            dedup_key = f"run:{run_id_val}:{digest}" if run_id_val else f"dig:{digest}"
            if dedup_key in seen_identities:
                continue
            seen_identities.add(dedup_key)

            owner = report.summary.project_id or (str(reg_match.get("project_id") or "") if reg_match else "")
            rev_val = report.summary.project_revision or (int(reg_match.get("project_revision") or 0) if reg_match else 0)
            if not owner:
                owner = links.get(digest, "")
                legacy[digest] = (owner, f"{report.summary.asset_name} · {_stamp(report.summary)} · {digest[:8]}")
            owners[path] = owner
            revisions_by_path[path] = rev_val
            if scope == "*" or scope == (owner or "-"):
                runs.append((report, path))
        except (OSError, ValueError):
            st.warning(f"Bỏ qua báo cáo không đọc được trong {path.parent.name}")
    runs.sort(key=lambda pair: str(pair[0].summary.generated_at), reverse=True)
    st.markdown(f"### Lịch sử · {len(runs)}")
    rows = []
    st.button("Làm mới", type="tertiary", on_click=_refresh_history)
    if runs and "webva_report" not in st.session_state:
        st.session_state.webva_report = runs[0][0]
        st.session_state.origin = str(runs[0][1].parent)
    query = st.text_input("Tìm báo cáo", placeholder="Tên ứng dụng, thư mục, mã…", key="report_query").strip().casefold()
    matches = 0
    for report, path in runs:
        s = report.summary
        diag = infer_report_diagnostics(report)
        if path.is_relative_to(PROJECT_OUTPUT):
            name = path.parent.relative_to(PROJECT_OUTPUT).as_posix()
        elif path.is_relative_to(Path("output").resolve()):
            name = path.parent.relative_to(Path("output").resolve()).as_posix()
        else:
            name = path.parent.as_posix()
        mode = {
            "case_cev": "Case · CEV",
            "case_baseline": "Case · Baseline",
            "alert_level": "Alert-Level",
        }.get(path.parent.name, "")
        label = f"{s.asset_name} · {mode}" if mode else s.asset_name
        status_short = {"COMPLETED": "OK", "COMPLETED_WITH_WARNINGS": "WARN", "FAILED": "FAIL"}.get(
            diag["run_status"], diag["run_status"]
        )
        project = projects.get(owners[path])
        eff_rev = revisions_by_path.get(path, s.project_revision)
        rows.append({"Dự án": project.label if project else owners[path] or "Chưa gán",
                     "Tài sản khi chạy": s.asset_name, "Phiên bản": f"v{eff_rev}" if eff_rev else "—", "Dataset": s.dataset_id or "-", "Trạng thái": diag["run_status"],
                     "Thời gian": _stamp(s), "Cấu hình": mode or f"{s.granularity_mode}/{s.prompt_strategy}", "Case": s.total_verified_cases,
                     "TP": s.tp_count, "Rà soát": s.uncertain_count, "FP": s.fp_count,
                     "Mô hình": s.llm_model, "Giây": round(s.duration_sec, 1),
                     "Run ID": s.run_id or s.report_id, "Thư mục": name})
        if scope == "*" and project:
            label = f"{label} · {project.project_id[:8]}"
        if query not in f"{label} {name} {s.asset_name} {s.report_id} {s.run_id} {s.dataset_id}".casefold():
            continue
        matches += 1
        active = st.session_state.get("origin") == str(path.parent)
        if st.button(f"**{label}** [{status_short}]  \n{_stamp(s)} · {s.total_verified_cases} case", key=str(path),
                     type="primary" if active else "secondary", help=name, width="stretch"):
            st.session_state.webva_report = report
            st.session_state.origin = str(path.parent)
            st.session_state.pop("run_notice", None)
            st.session_state.next_page = "Tổng quan"
            st.rerun()
    if query and not matches:
        st.caption("Không tìm thấy báo cáo phù hợp.")
    return rows, [path for _, path in runs], legacy


def _project_picker(projects):
    labels = {"*": "Tất cả dự án", "-": "Chưa gán", "+": "Tạo dự án mới"}
    labels.update({pid: item.label for pid, item in projects.items()})
    opening = st.session_state.pop("open_project", None)
    if st.button("Thêm dự án", type="primary", width="stretch"):
        opening = "+"
        st.session_state.next_page = "Dự án"
    if opening or st.session_state.get("project_scope") not in labels:
        st.session_state.project_scope = opening if opening in labels else "*"
    scope = st.selectbox("Dự án đang chọn", list(labels), format_func=labels.get, key="project_scope")
    if opening or scope != st.session_state.get("prev_scope"):
        fresh_report = st.session_state.get("webva_report")
        keep_run = bool(st.session_state.pop("just_completed", False) and opening and fresh_report and fresh_report.summary.project_id == opening)
        if keep_run:
            previous_notice = st.session_state.get("run_notice")
        else:
            previous_notice = None
        for key in list(st.session_state):
            if keep_run and key in {"origin", "webva_artifacts", "webva_report"}:
                continue
            if key in {"origin", "webva_artifacts", "webva_report", "run_notice", "report_query"} or key.startswith(("eval_", "offline_", "auth_", "cookie_", "cache_", "input_", "path_", "old_", "setup_", "hosts_", "load_existing_json_")):
                st.session_state.pop(key, None)
        if previous_notice:
            st.session_state.run_notice = previous_notice
        if "prev_scope" in st.session_state and not opening:
            st.session_state.next_page = "Dự án" if scope == "+" else "Tổng quan"
        st.session_state.prev_scope = scope
    if scope in projects:
        st.caption(f"Hồ sơ v{projects[scope].revision} · {scope[:8]}")
        if st.button("Hồ sơ và thêm case", width="stretch"):
            st.session_state.next_page = "Dự án"
    return scope


def main() -> None:
    st.set_page_config(
        page_title="WebVA-Agents",
        layout="wide",
    )
    st.html("""
    <style>
    .block-container {max-width:1300px;padding-top:3.6rem}
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0}
    [data-testid="stSidebar"] button[kind] {justify-content:flex-start;text-align:left;border-radius:12px;padding:9px 14px}
    [data-testid="stSidebar"] button[kind="primary"] {background:#104956;color:white;border-color:#29bcaf}
    [data-testid="stSidebar"] button p {font-size:13px;line-height:1.6}
    [data-testid="stSidebar"] button strong {font-size:15px}
    [role="tab"][aria-selected="true"] p {color:#26ae9f}
    .brand {background:linear-gradient(115deg,#102540,#10555e);color:white;padding:17px 22px;border-radius:15px;overflow-wrap:anywhere}
    .brand b {font-size:1.35rem} .brand div {color:#bde6e7;margin-top:4px;font-size:14px}
    .scores {display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px}
    .scores>div,.bars {border:1px solid #8099ac44;border-radius:12px;background:#839bb009;padding:14px}
    .scores>div {border-top:3px solid var(--accent);font-size:13px;padding:12px 10px}
    .scores b {display:block;font-size:clamp(19px,2.7vw,30px);overflow-wrap:anywhere}
    .bars>div {display:grid;grid-template-columns:98px 1fr 28px;align-items:center;gap:9px;font-size:14px;margin-top:9px}
    .bars i,.bars em {display:block;height:9px;border-radius:6px;background:#8099ac26}
    .bars b {text-align:right}
    @media(max-width:790px){.scores{grid-template-columns:1fr 1fr}}
    </style>
    """)
    try:
        registry = Registry(Path(os.getenv("WEBVA_PROJECT_HOME") or PROJECT_OUTPUT))
        projects, links = registry.read()
        registered_runs = registry.list_runs()
    except (sqlite3.Error, ValueError, OSError):
        st.error("Không đọc được kho dự án. Kiểm tra quyền truy cập và dữ liệu lưu trên máy.")
        return
    with st.sidebar:
        scope = _project_picker(projects)
        current = projects.get(scope)
        history, saved_jsons, legacy = _history(scope, projects, links, registered_runs=registered_runs)
        if current and not history:
            st.caption("Dự án chưa có báo cáo. Mở hồ sơ để liên kết báo cáo cũ.")
    report = st.session_state.get("webva_report")
    st.html('<div class="brand"><b>WebVA-Agents</b></div>')
    if "next_page" in st.session_state:
        st.session_state.page = st.session_state.pop("next_page")
    dashboard, inspector, setup, evaluation = st.tabs(
        ["Tổng quan", "Chi tiết case", "Dự án", "Thực nghiệm"], key="page", on_change="rerun"
    )
    with dashboard:
        if report:
            st.subheader(report.summary.asset_name)
            rep_pid = report.summary.project_id
            rep_rev = report.summary.project_revision
            rep_proj = current or (projects.get(rep_pid) if rep_pid else None)
            if rep_proj:
                hist_prof = registry.read_profile_version(rep_proj.project_id, rep_rev) if rep_rev else None
                rev_txt = f"v{rep_rev}" if rep_rev else "báo cáo cũ"
                if hist_prof is not None and rep_proj.revision != rep_rev:
                    rev_txt += f" ({hist_prof.asset.exposure}/{hist_prof.asset.environment_tier} · hồ sơ hiện tại v{rep_proj.revision})"
                st.caption(f"Dự án {rep_proj.label} · Hồ sơ lúc chạy: {rev_txt}")
        if len(history) > 1:
            with st.expander(f"So sánh {len(history)} báo cáo đã lưu"):
                st.caption("Kéo ngang để xem ứng dụng, mô hình, thời lượng, mã báo cáo và thư mục.")
                st.dataframe(history, hide_index=True, width="stretch")
                st.caption("Giờ địa phương của máy chạy WebVA. TP và FP là nhãn dự đoán.")
        _render_tab_dashboard()
    with inspector:
        _render_tab_case_inspector()
    with setup:
        _render_tab_setup(registry, current, legacy)
    with evaluation:
        _render_tab_evaluation(saved_jsons, scope)


if __name__ == "__main__":
    main()
