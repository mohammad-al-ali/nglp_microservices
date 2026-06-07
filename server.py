from fastapi import FastAPI, UploadFile, File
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
print("✅ Whisper model is ready! Waiting for transcription requests...")

def format_arabic_for_console(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        # تشكيل وتوصيل الأحرف العربية وعكس الاتجاه لتتطابق مع قراءة كونسول ويندوز اليسار-يمين
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text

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

        print(f"\n📊 [Transcription Started] Total Duration: {info.duration:.2f}s | Detected Language: {info.language} (Confidence: {info.language_probability * 100:.1f}%)")

        results = []
        total_duration = info.duration if info.duration > 0 else 1

        for segment in segments:
            # حساب نسبة التقدم ديناميكياً بناء على زمن انتهاء الجزء
            percent = min(100.0, (segment.end / total_duration) * 100)
            print(f"🔹 [Transcribing] Progress: {percent:.1f}% | Range: [{segment.start:.1f}s -> {segment.end:.1f}s] | Text: {format_arabic_for_console(segment.text.strip())}")
            
            results.append({
                "start": int(segment.start),  # وقت البداية بالثواني
                "end": int(segment.end),      # وقت النهاية بالثواني
                "text": segment.text.strip()  # النص
            })

        print("✅ [Completed] Video transcription completed successfully!\n")

        # 4. تنظيف وحذف الملف المؤقت
        os.remove(temp_file_path)

        # 5. إرجاع النتيجة كـ JSON نظيف يفهمه Spring Boot
        return {"transcription": results}

    except Exception as e:
        # في حال حدوث خطأ، نتأكد من حذف الملف المؤقت
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        return {"error": str(e)
}


#to run this Service "python -m uvicorn server:app --port 8000"