from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from faster_whisper import WhisperModel
import shutil
import os

app = FastAPI()

# 1. إعداد نموذج الذكاء الاصطناعي (Whisper Model)
# تمت الترقية إلى النموذج "small" متعدد اللغات (أقوى بـ 3.3 مرات من base) لضمان دقة منقطعة النظير في فهم اللهجة العامية والكلمات التقنية المعقدة.
# عند التشغيل لأول مرة، يحتاج الاتصال بالإنترنت لتحميل النموذج وحفظه محلياً في جهازك.
# بعد التحميل الأول، سيعمل النموذج أوفلاين بالكامل (100% Offline) دون الحاجة لإنترنت أثناء المناقشة!
model_size = "small"

print("⏳ Loading Whisper multilingual 'small' model (downloading on first run)...")
# استخدام int8 و cpu يضمن تشغيل النموذج بسرعة فائقة وبدون استهلاك كبير للرام على أي معالج عادي
model = WhisperModel(model_size, device="cpu", compute_type="int8")
print("✅ Whisper model is ready!")


def format_arabic_for_console(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        # تشكيل وتوصيل الأحرف العربية وعكس الاتجاه لتتطابق مع قراءة كونسول ويندوز اليسار-يمين
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text


# ---------------------------------------------------------------------------
# الترجمة الآلية — أوفلاين عبر argos-translate (محرّك LibreTranslate).
#   - بلا مفاتيح، بلا توكِنز، بلا حدود معدّل، ويعمل بلا إنترنت بعد تنزيل النموذج.
#   - النموذج (en→ar، ~100MB) يُنزَّل تلقائياً مرة واحدة عند أول طلب (يحتاج إنترنت لمرة).
#   - نترجم كل مقطع على حدة للحفاظ على توقيته بدقة.
# ---------------------------------------------------------------------------
import argostranslate.package
import argostranslate.translate

_ARGOS_STATUS = {}   # (from, to) -> True/False


def _norm_lang(code: str) -> str:
    c = (code or "").lower().strip()
    if not c or c == "auto":
        return "en"          # مسار الترجمة لدينا لا يُستدعى إلا لمصدر غير عربي
    return c[:2] if len(c) > 2 else c


def _ensure_argos_pair(from_code: str, to_code: str) -> bool:
    """يتأكد أن زوج اللغة مثبّت (ويثبّته من الفهرس عند الحاجة). يُخزّن النتيجة."""
    key = (from_code, to_code)
    if key in _ARGOS_STATUS:
        return _ARGOS_STATUS[key]
    try:
        langs = argostranslate.translate.get_installed_languages()
        src = next((l for l in langs if l.code == from_code), None)
        dst = next((l for l in langs if l.code == to_code), None)
        if src and dst and src.get_translation(dst):
            _ARGOS_STATUS[key] = True
            return True

        print(f"⬇️  [Argos] installing translation model {from_code} → {to_code} (one-time download)...")
        argostranslate.package.update_package_index()
        available = argostranslate.package.get_available_packages()
        pkg = next((p for p in available if p.from_code == from_code and p.to_code == to_code), None)
        if pkg is None:
            print(f"⚠️  [Argos] no package available for {from_code} → {to_code}")
            _ARGOS_STATUS[key] = False
            return False
        argostranslate.package.install_from_path(pkg.download())
        print(f"✅ [Argos] model {from_code} → {to_code} ready.")
        _ARGOS_STATUS[key] = True
        return True
    except Exception as e:
        print(f"⚠️  [Argos] setup failed for {from_code} → {to_code}: {e}")
        _ARGOS_STATUS[key] = False
        return False


def warmup_translation():
    """تحميل نموذج en→ar وتسخين مسار الترجمة عند الإقلاع كي لا يبطئ أول طلب حقيقي."""
    try:
        print("⏳ Warming up offline translator (en → ar)...")
        if _ensure_argos_pair("en", "ar"):
            argostranslate.translate.translate("warm up", "en", "ar")
            print("✅ Offline translator ready.")
        else:
            print("⚠️  Offline translator model not available yet (will retry on first request).")
    except Exception as e:
        print(f"⚠️  Translator warmup skipped: {e}")


def translate_segments(segments, source_lang: str, target_lang: str):
    src = _norm_lang(source_lang)
    tgt = _norm_lang(target_lang)
    ready = _ensure_argos_pair(src, tgt)

    out = []
    failures = 0
    for original in segments:
        original_text = original.get("text", "")
        translated = original_text
        if ready and original_text.strip():
            try:
                res = argostranslate.translate.translate(original_text, src, tgt)
                if res and res.strip():
                    translated = res
                else:
                    failures += 1
            except Exception:
                failures += 1
        elif original_text.strip():
            failures += 1

        out.append({
            "index": original.get("index", len(out)),
            "start": int(original.get("start", 0)),
            "end": int(original.get("end", 0)),
            "text": (translated or original_text).strip(),
        })

    if failures:
        print(f"⚠️  [Translate] {failures}/{len(segments)} segments kept original (translation unavailable).")
    return out


@app.post("/transcribe")
async def transcribe_video(file: UploadFile = File(...)):
    # 2. إنشاء مسار لملف مؤقت لحفظ الفيديو القادم من Spring Boot
    temp_file_path = f"temp_{file.filename}"

    # حفظ الملف في الجهاز مؤقتاً
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 3. تشغيل سحر الذكاء الاصطناعي لاستخراج النص والتوقيت
        # تم تكوين موجه أولي (General Context Prompt) عام وشامل لشرح الدروس والبرمجيات واللهجة العامية دون كتابة أسماء لغات بعينها
        general_prompt = (
            "مرحباً بكم في هذه المحاضرة التعليمية لشرح البرمجة وكتابة الأكواد وتصميم الأنظمة. "
            "النهاردة شغالين على شرح الفريمورك، الداتا، الباك إند والفرونت إند، وتتبع الكود خطوة بخطوة زي ما شفنا المحاضرة اللي فاتت."
        )
        segments, info = model.transcribe(
            temp_file_path,
            beam_size=5,
            initial_prompt=general_prompt,
            temperature=0.0  # ضبط الحرارة لصفر يمنع الهلوسة ويضمن تفريغاً مستقراً ومتناسقاً
        )

        detected_language = (info.language or "").lower()
        print(f"\n📊 [Transcription Started] Total Duration: {info.duration:.2f}s | Detected Language: {detected_language} (Confidence: {info.language_probability * 100:.1f}%)")

        results = []
        total_duration = info.duration if info.duration > 0 else 1

        for i, segment in enumerate(segments):
            # حساب نسبة التقدم ديناميكياً بناء على زمن انتهاء الجزء
            percent = min(100.0, (segment.end / total_duration) * 100)
            print(f"🔹 [Transcribing] Progress: {percent:.1f}% | Range: [{segment.start:.1f}s -> {segment.end:.1f}s] | Text: {format_arabic_for_console(segment.text.strip())}")

            results.append({
                "index": i,
                "start": int(segment.start),  # وقت البداية بالثواني
                "end": int(segment.end),      # وقت النهاية بالثواني
                "text": segment.text.strip()  # النص
            })

        # ترجمة عربية آلية مجانية — فقط عندما يكون مصدر الفيديو غير عربي.
        # (فيديو عربي لا يحتاج ترجمة؛ لا نُنتج نسخة إنكليزية إطلاقاً.)
        translation = None
        if detected_language and not detected_language.startswith("ar"):
            print(f"🌐 [Translation] Translating {len(results)} segments {detected_language} -> ar offline (argos)...")
            try:
                translation = translate_segments(results, detected_language, "ar")
                print(f"✅ [Translation] {len(translation)} Arabic segments produced.")
            except Exception as te:
                print(f"⚠️ [Translation] Failed, skipping Arabic translation: {te}")
                translation = None

        print("✅ [Completed] Video transcription completed successfully!\n")

        # 4. تنظيف وحذف الملف المؤقت
        os.remove(temp_file_path)

        # 5. إرجاع النتيجة كـ JSON نظيف يفهمه Spring Boot
        return {
            "language": detected_language,
            "duration": float(info.duration or 0),  # المدة الكلية للفيديو بالثواني — يخزّنها الباك إند في durationSeconds
            "transcription": results,
            "translation": translation,  # عربي؛ null إذا كان المصدر عربياً أو فشلت الترجمة
        }

    except Exception as e:
        # في حال حدوث خطأ، نتأكد من حذف الملف المؤقت
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        return {"error": str(e)}


class TranslateRequest(BaseModel):
    segments: list
    source: str = "auto"
    target: str = "ar"


@app.post("/translate")
async def translate_endpoint(req: TranslateRequest):
    """ترجمة مقاطع تفريغ جاهزة (بلا إعادة تفريغ) — يستدعيها الباك إند لإعادة التوليد اليدوي."""
    if not req.segments:
        return {"segments": []}
    try:
        translated = translate_segments(req.segments, req.source, req.target)
        print(f"✅ [/translate] {len(translated)} segments {req.source} -> {req.target}")
        return {"segments": translated}
    except Exception as e:
        print(f"❌ [/translate] {e}")
        return {"error": str(e)}


@app.on_event("startup")
async def _on_startup():
    warmup_translation()
    print("✅ Service ready. Waiting for requests...")


# to run this Service "python -m uvicorn server:app --port 8000"
# dependencies: pip install -r requirements.txt
# (fastapi, uvicorn, faster-whisper, argostranslate, arabic-reshaper, python-bidi)
# أول طلب ترجمة ينزّل نموذج en→ar (~100MB) مرة واحدة، ثم يعمل أوفلاين بالكامل.
