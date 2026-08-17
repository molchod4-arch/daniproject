# מסלול לפריסה חיה (Production)

## ✅ כבר בוצע
1. האפליקציה רצה ונבדקה מקומית (הרשמה, התחברות, סריקה, תמחור)
2. עיצוב מודרני לכל האפליקציה
3. תוקנו 2 באגים באינטגרציית PayPlus מול התיעוד הרשמי:
   - אימות `api-key`/`secret-key` עבר מגוף הבקשה ל-HTTP headers
   - חתימת ה-webhook תוקנה מ-hex ל-Base64 (HMAC-SHA256) + נוספה בדיקת `user-agent`
4. הקוד נדחף ל-GitHub: https://github.com/molchod4-arch/daniproject
5. נוצר `SECRET_KEY` חזק לפרודקשן:
   ```
   64db98007900ac867e9c2119d1bb6dabf6212a681e94c7c2fd2afd9b9c4d3113
   ```

## ⏳ נשאר לעשות (לפי סדר)

| # | שלב | על מי |
|---|---|---|
| 1 | לפתוח חשבון סוחר ב-PayPlus (מסמכי עסק, ת.ז, אישור בנק) | אתה |
| 2 | לקבל מהדשבורד שלהם: `PAYPLUS_API_KEY`, `PAYPLUS_SECRET_KEY`, `PAYPLUS_PAYMENT_PAGE_UID` | אתה |
| 3 | להירשם ל-Render עם חשבון GitHub | אתה |
| 4 | ליצור Web Service ב-Render, לחבר את `daniproject`, להגדיר Build/Start Command | אתה (בהדרכה) |
| 5 | להזין משתני סביבה (`SECRET_KEY`, `PAYPLUS_SANDBOX=true`, `SCAN_HISTORY_DB_PATH`) | אתה |
| 6 | להוסיף דיסק קבוע ב-Render (Mount Path `/var/data`) | אתה |
| 7 | דיפלוי ראשון → כתובת ציבורית חיה (`https://...onrender.com`) | Render אוטומטית |
| 8 | לבדוק רכישה מלאה ב-sandbox **מהאתר החי** (לא localhost) - לוודא שה-webhook מגיע | ביחד |
| 9 | להזין מפתחות PayPlus אמיתיים ולעבור ל-`PAYPLUS_SANDBOX=false` | אתה |
| 10 | (מומלץ) להגדיר `SMTP_HOST`/`SMTP_PORT`/`SMTP_USER`/`SMTP_PASSWORD`/`MAIL_FROM` כדי ש"שכחתי סיסמה" ישלח מייל אמיתי | ביחד |

## פרטי Build/Start ל-Render

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn app:app`
- **Instance Type**: Starter (לא Free - נדרש בשביל דיסק קבוע)
- **Region**: Frankfurt (הכי קרוב לישראל)

## הערה
השלב היחיד שתלוי באישור חיצוני (לא טכני) הוא #1 - פתיחת חשבון PayPlus.
כל שאר השלבים אפשר להתחיל גם בלי לחכות למפתחות האמיתיים (במצב sandbox).
