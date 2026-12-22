import os, uuid, hmac, hashlib, secrets, time
from contextlib import closing

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel, Field

DATABASE_URL = os.environ["DATABASE_URL"]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
APP_SECRET = os.environ["APP_SECRET"]

app = FastAPI(title="Mint AI")
app.add_middleware(SessionMiddleware, secret_key=APP_SECRET, same_site="lax", https_only=True, max_age=60*60*24*14)

def db():
    return psycopg.connect(DATABASE_URL, connect_timeout=10)

def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return salt.hex() + ":" + digest.hex()

def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        actual = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
        return hmac.compare_digest(actual.hex(), digest_hex)
    except (ValueError, TypeError):
        return False

def current_user(request: Request):
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id,email,name FROM users WHERE id=%s", (user_id,))
            row = cur.fetchone()
    if not row:
        request.session.clear()
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return {"id": str(row[0]), "email": row[1], "name": row[2]}

@app.on_event("startup")
def startup():
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("""CREATE TABLE IF NOT EXISTS users (
                id UUID PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
                password_hash TEXT, google_sub TEXT UNIQUE, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""CREATE TABLE IF NOT EXISTS conversations (
                id UUID PRIMARY KEY, user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New chat', created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES users(id) ON DELETE CASCADE")
            cur.execute("CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages(conversation_id,id)")
            cur.execute("CREATE INDEX IF NOT EXISTS conversations_user_updated_idx ON conversations(user_id,updated_at DESC)")
        conn.commit()

class Credentials(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    name: str | None = Field(default=None, max_length=80)

class ChatRequest(BaseModel):
    conversation_id: uuid.UUID | None = None
    message: str = Field(min_length=1, max_length=12000)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

@app.get("/api/auth/me")
def auth_me(request: Request):
    try:
        return {"user": current_user(request)}
    except HTTPException as e:
        if e.status_code == 401:
            return {"user": None}
        raise

@app.post("/api/auth/register")
def register(data: Credentials, request: Request):
    email = data.email.strip().lower()
    if "@" not in email:
        raise HTTPException(400, "Enter a valid email address.")
    user_id = uuid.uuid4()
    name = (data.name or email.split("@")[0]).strip()[:80]
    try:
        with closing(db()) as conn:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO users(id,email,name,password_hash) VALUES(%s,%s,%s,%s)", (user_id,email,name,hash_password(data.password)))
            conn.commit()
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, "An account with this email already exists.")
    request.session.clear()
    request.session["user_id"] = str(user_id)
    return {"user":{"id":str(user_id),"email":email,"name":name}}

@app.post("/api/auth/login")
def login(data: Credentials, request: Request):
    email = data.email.strip().lower()
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id,email,name,password_hash FROM users WHERE email=%s", (email,))
            row = cur.fetchone()
    if not row or not row[3] or not verify_password(data.password,row[3]):
        raise HTTPException(401, "Email or password is incorrect.")
    request.session.clear()
    request.session["user_id"] = str(row[0])
    return {"user":{"id":str(row[0]),"email":row[1],"name":row[2]}}

@app.post("/api/auth/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok":True}

@app.get("/api/conversations")
def conversations(request: Request):
    user = current_user(request)
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id,title,updated_at FROM conversations WHERE user_id=%s ORDER BY updated_at DESC LIMIT 100",(user["id"],))
            rows=cur.fetchall()
    return {"conversations":[{"id":str(r[0]),"title":r[1],"updated_at":r[2].isoformat()} for r in rows]}

@app.get("/api/history/{conversation_id}")
def history(conversation_id: uuid.UUID, request: Request):
    user=current_user(request)
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM conversations WHERE id=%s AND user_id=%s",(conversation_id,user["id"]))
            if not cur.fetchone():
                raise HTTPException(404,"Conversation not found.")
            cur.execute("SELECT role,content FROM messages WHERE conversation_id=%s AND user_id=%s ORDER BY id",(conversation_id,user["id"]))
            rows=cur.fetchall()
    return {"messages":[{"role":r[0],"content":r[1]} for r in rows]}

@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: uuid.UUID, request: Request):
    user=current_user(request)
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM messages WHERE conversation_id=%s AND user_id=%s",(conversation_id,user["id"]))
            cur.execute("DELETE FROM conversations WHERE id=%s AND user_id=%s",(conversation_id,user["id"]))
        conn.commit()
    return {"ok":True}

@app.patch("/api/conversations/{conversation_id}")
def rename_conversation(conversation_id: uuid.UUID, request: Request, data: dict):
    user=current_user(request)
    title=str(data.get("title","")).strip()[:100]
    if not title: raise HTTPException(400,"Title cannot be empty.")
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE conversations SET title=%s,updated_at=NOW() WHERE id=%s AND user_id=%s",(title,conversation_id,user["id"]))
            if cur.rowcount==0: raise HTTPException(404,"Conversation not found.")
        conn.commit()
    return {"ok":True}

@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request):
    user=current_user(request)
    if not GROQ_API_KEY:
        raise HTTPException(503,"The AI service is not configured.")
    conversation_id=payload.conversation_id or uuid.uuid4()
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM conversations WHERE id=%s AND user_id=%s",(conversation_id,user["id"]))
            exists=cur.fetchone()
            if not exists:
                if payload.conversation_id:
                    raise HTTPException(404,"Conversation not found. Start a new chat.")
                cur.execute("INSERT INTO conversations(id,user_id,title) VALUES(%s,%s,%s)",(conversation_id,user["id"],payload.message[:48]))
            cur.execute("SELECT role,content FROM messages WHERE conversation_id=%s AND user_id=%s ORDER BY id DESC LIMIT 20",(conversation_id,user["id"]))
            previous=list(reversed(cur.fetchall()))
            cur.execute("INSERT INTO messages(conversation_id,user_id,role,content) VALUES(%s,%s,'user',%s)",(conversation_id,user["id"],payload.message))
            cur.execute("UPDATE conversations SET updated_at=NOW() WHERE id=%s",(conversation_id,))
        conn.commit()
    messages=[{"role":"system","content":"You are a helpful, clear, friendly AI assistant. Give accurate answers and explain complex topics simply."}]
    messages.extend({"role":r,"content":c} for r,c in previous)
    messages.append({"role":"user","content":payload.message})
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response=await client.post("https://api.groq.com/openai/v1/chat/completions",headers={"Authorization":"Bearer "+GROQ_API_KEY},json={"model":GROQ_MODEL,"messages":messages,"temperature":0.7})
        response.raise_for_status()
        answer=response.json()["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502,f"AI provider returned {exc.response.status_code}. Check Groq model configuration.") from exc
    except (httpx.HTTPError,KeyError,IndexError,ValueError) as exc:
        raise HTTPException(502,"Could not get a response from the AI provider.") from exc
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO messages(conversation_id,user_id,role,content) VALUES(%s,%s,'assistant',%s)",(conversation_id,user["id"],answer))
            cur.execute("UPDATE conversations SET updated_at=NOW() WHERE id=%s",(conversation_id,))
        conn.commit()
    return {"reply":answer,"conversation_id":str(conversation_id)}

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mint AI</title>
<style>
:root{color-scheme:dark;--bg:#050b09;--panel:rgba(11,23,18,.82);--line:rgba(100,230,164,.17);--muted:#91a99b;--accent:#63e6a3;--mint:#a8ffd0;--emerald:#12a86b}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:#effff5;font:15px Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial;min-height:100vh;overflow-x:hidden}
#stars{position:fixed;inset:0;z-index:-3;background:radial-gradient(ellipse at 15% 8%,rgba(12,112,70,.25),transparent 42%),radial-gradient(ellipse at 88% 82%,rgba(5,82,55,.23),transparent 38%),linear-gradient(145deg,#050b09,#07130e 52%,#040907)}
#stars:before{content:"";position:absolute;inset:0;opacity:.19;background-image:linear-gradient(rgba(119,255,179,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(119,255,179,.07) 1px,transparent 1px);background-size:54px 54px;mask-image:linear-gradient(to bottom,black,transparent 90%)}
.aurora{position:fixed;width:58vw;height:58vw;filter:blur(100px);opacity:.2;border-radius:50%;z-index:-2;pointer-events:none;animation:float 19s ease-in-out infinite alternate;background:conic-gradient(from 90deg,#0b9c64,#7affb5,#075e43,#19b979);top:-25vw;left:28vw}
@keyframes float{to{transform:translate3d(12vw,22vh,0) rotate(125deg) scale(1.2)}}
@keyframes bob{0%,100%{transform:translateY(0) rotateY(-8deg) rotateX(5deg)}50%{transform:translateY(-13px) rotateY(12deg) rotateX(-8deg)}}
@keyframes pulse{50%{box-shadow:0 0 55px #36e99555,0 0 110px #12a86b22}}
@keyframes appear{from{opacity:0;transform:translateY(9px)}to{opacity:1;transform:none}}
.layout{display:flex;min-height:100vh}
.side{width:282px;background:rgba(4,13,9,.82);backdrop-filter:blur(26px);border-right:1px solid var(--line);padding:22px 17px;display:flex;flex-direction:column;gap:16px;z-index:2;box-shadow:12px 0 50px #0002}
.brand{font-size:21px;font-weight:850;letter-spacing:-.8px;padding:6px 9px;color:#dfffee}
.brand span{background:linear-gradient(100deg,#d2ffe4,#53e99d 55%,#13a86b);background-clip:text;-webkit-background-clip:text;color:transparent}
.new,.authbtn,.history button{border:1px solid var(--line);background:rgba(143,255,190,.045);color:#eafff1;padding:12px 14px;border-radius:13px;cursor:pointer;text-align:left;transition:transform .22s,border-color .22s,background .22s,box-shadow .22s}
.new{background:linear-gradient(115deg,rgba(26,153,94,.2),rgba(30,89,61,.13));border-color:#4cce8a55}
.new:hover,.authbtn:hover,.history button:hover{background:rgba(64,221,139,.13);border-color:#63e6a388;transform:translateY(-2px);box-shadow:0 8px 24px #12a86b18}
.section{font-size:10px;color:#779888;text-transform:uppercase;letter-spacing:1.8px;padding:9px 9px 0;font-weight:700}
.history{display:flex;flex-direction:column;gap:7px;overflow:auto;max-height:48vh}
.history button{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:10px 12px;color:#b9d4c5}
.history button.active{border-color:#63e6a388;background:#123b29;color:#eafff1;box-shadow:inset 3px 0 #54e69a}
.account{margin-top:auto;border-top:1px solid var(--line);padding-top:15px}
.profile{font-size:13px;color:#d2e9dc;margin:8px 4px;overflow-wrap:anywhere}
.authbtn{width:100%;text-align:center;margin-top:7px}
.muted{color:var(--muted);font-size:12px;line-height:1.6}
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.top{height:66px;border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 30px;color:#dfffee;backdrop-filter:blur(18px);background:rgba(5,14,9,.35);font-weight:650;letter-spacing:.1px}
.top small{margin-left:auto;color:#789b87;font-size:11px;font-weight:500}
.chat{width:min(880px,100%);margin:0 auto;padding:32px 26px 155px;flex:1}
.welcome{text-align:center;margin:10vh auto 42px}
.orb{width:94px;height:94px;border-radius:30px;background:radial-gradient(circle at 28% 22%,#e2ffed 0,#9afac0 15%,#32d987 43%,#087c4e 75%,#03432c 100%);display:grid;place-items:center;margin:0 auto 27px;font-size:39px;color:#063b27;text-shadow:0 2px 12px #e8fff2aa;transform-style:preserve-3d;animation:bob 6s ease-in-out infinite,pulse 4s ease-in-out infinite;box-shadow:0 22px 65px #0bbd7044,inset 0 2px 8px #effff0aa,inset 0 -12px 22px #003c28}
.welcome h1{font-size:clamp(29px,4.4vw,43px);letter-spacing:-1.8px;margin:0 0 11px;background:linear-gradient(100deg,#f1fff6,#a5f8c5 52%,#55d995);background-clip:text;-webkit-background-clip:text;color:transparent}
.welcome p{color:#91ad9c;font-size:14px}
.msg{display:flex;gap:14px;margin:25px 0;line-height:1.8;white-space:pre-wrap;overflow-wrap:anywhere;animation:appear .3s ease}
.avatar{width:34px;height:34px;flex:0 0 34px;border-radius:12px;background:#172b21;border:1px solid #6ed99a35;display:grid;place-items:center;color:#d9ffea;font-size:12px}
.assistant .avatar{background:linear-gradient(145deg,#a8ffd0,#20bd78 65%,#08784c);color:#063b27;border:0;box-shadow:0 5px 20px #20bd7830}
.content{padding:3px 0;max-width:100%;color:#e4f5ea}
.composer-wrap{position:fixed;bottom:0;left:282px;right:0;padding:26px;background:linear-gradient(transparent,rgba(4,11,7,.96) 35%)}
.composer{width:min(820px,100%);margin:auto;border:1px solid #54d99055;background:rgba(10,25,17,.9);backdrop-filter:blur(25px);border-radius:20px;padding:12px;display:flex;gap:11px;align-items:end;box-shadow:0 18px 70px #0009,0 0 35px #16c87812;transition:border-color .2s,box-shadow .2s}
.composer:focus-within{border-color:#68e9a0aa;box-shadow:0 18px 70px #0009,0 0 0 3px #32d98713,0 0 40px #16c87820}
.composer textarea{resize:none;flex:1;background:transparent;border:0;outline:0;color:#f2fff6;font:inherit;line-height:1.6;max-height:180px;padding:8px}
.composer textarea::placeholder{color:#789888}
.send{width:44px;height:44px;border:0;border-radius:14px;background:linear-gradient(140deg,#b5ffd0,#36d989 55%,#0a995e);color:#063b27;font-size:22px;font-weight:800;cursor:pointer;box-shadow:0 5px 18px #12b96c40;transition:transform .2s,filter .2s}
.send:hover{transform:translateY(-2px) scale(1.03);filter:brightness(1.08)}
.send:disabled{opacity:.45;cursor:wait}
.disclaimer{text-align:center;color:#678473;font-size:10px;margin:11px auto 0;letter-spacing:.2px}
.modal{position:fixed;inset:0;background:#020906c9;backdrop-filter:blur(14px);display:none;place-items:center;z-index:10;padding:18px}
.modal.show{display:grid}
.dialog{width:min(420px,100%);background:linear-gradient(145deg,rgba(16,38,26,.98),rgba(7,20,13,.98));border:1px solid #64df9855;border-radius:24px;padding:27px;box-shadow:0 25px 100px #000d,0 0 50px #12a86b17}
.dialog h2{margin:0 0 6px;color:#eafff1;letter-spacing:-.5px}
.dialog input{width:100%;margin-top:12px;background:#07130c;border:1px solid #315b42;border-radius:12px;padding:14px;color:white;outline:none;transition:border-color .2s,box-shadow .2s}
.dialog input:focus{border-color:#63e6a3;box-shadow:0 0 0 3px #32d98718}
.dialog button{width:100%;margin-top:12px}
.primary{background:linear-gradient(110deg,#a8ffd0,#38d98b 55%,#0b9d60);border:0;color:#063b27;text-align:center;font-weight:750}
.close{float:right;background:none;border:0;color:#9bb8a6;width:auto!important;margin:0!important;padding:0!important;cursor:pointer}
@media(max-width:720px){.side{width:76px;padding:15px 8px}.brand{font-size:0}.brand:first-letter{font-size:21px}.new{font-size:0;text-align:center;padding:12px}.new:after{content:'+';font-size:20px}.section,.history,.account .profile,.account .muted{display:none}.account{padding-top:8px}.authbtn{font-size:0;padding:10px}.authbtn:after{content:'Account';font-size:11px}.composer-wrap{left:76px;padding:12px}.top{padding:0 15px}.chat{padding:22px 14px 135px}.top small{font-size:9px}.welcome{margin-top:9vh}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important}}

/* Ambient 3D layers */
#particleCanvas{position:fixed;inset:0;width:100%;height:100%;z-index:-1;pointer-events:none;opacity:.62}
.mouse-glow{position:fixed;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(420px circle at var(--mx,50%) var(--my,40%),rgba(55,235,143,.105),transparent 68%)}
.noise{position:fixed;inset:0;z-index:4;pointer-events:none;opacity:.035;background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.92' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.7'/%3E%3C/svg%3E")}
.float-orb{position:fixed;z-index:-1;pointer-events:none;border-radius:50%;filter:blur(1px);opacity:.32;transform-style:preserve-3d}
.float-orb.one{width:170px;height:170px;right:8%;top:22%;background:radial-gradient(circle at 30% 25%,#d8ffe8,#34d98b 25%,#087348 65%,transparent 72%);box-shadow:inset -18px -20px 35px #003b27aa,0 0 65px #25d98733;animation:orbDrift 15s ease-in-out infinite}
.float-orb.two{width:90px;height:90px;left:32%;bottom:16%;background:radial-gradient(circle at 30% 25%,#c8ffdd,#23bd77 40%,#075d3c 75%);box-shadow:inset -10px -12px 22px #003b27aa,0 0 45px #25d98733;animation:orbDrift 19s ease-in-out infinite reverse}
@keyframes orbDrift{0%,100%{transform:translate3d(0,0,0) rotateX(0) rotateY(0)}50%{transform:translate3d(-25px,30px,40px) rotateX(35deg) rotateY(50deg)}}
.wire-cube{position:fixed;right:17%;top:48%;width:66px;height:66px;z-index:-1;pointer-events:none;perspective:500px;opacity:.35}
.wire-cube .cube{position:absolute;inset:0;transform-style:preserve-3d;animation:cubeSpin 18s linear infinite}
.wire-cube i{position:absolute;inset:0;border:1px solid #72f4ad;box-shadow:inset 0 0 16px #2de58b19,0 0 14px #2de58b22;background:#35d98b08}
.wire-cube i:nth-child(1){transform:translateZ(33px)}.wire-cube i:nth-child(2){transform:rotateY(180deg) translateZ(33px)}.wire-cube i:nth-child(3){transform:rotateY(90deg) translateZ(33px)}.wire-cube i:nth-child(4){transform:rotateY(-90deg) translateZ(33px)}.wire-cube i:nth-child(5){transform:rotateX(90deg) translateZ(33px)}.wire-cube i:nth-child(6){transform:rotateX(-90deg) translateZ(33px)}
@keyframes cubeSpin{to{transform:rotateX(360deg) rotateY(360deg) rotateZ(180deg)}}
.orb{position:relative;transition:transform .35s ease,filter .35s}
.welcome:hover .orb{transform:translateY(-5px) rotateY(18deg) rotateX(-12deg) scale(1.04);filter:brightness(1.12)}
.history button,.new,.authbtn,.send{transform-style:preserve-3d;will-change:transform}
.history button:hover{transform:perspective(500px) translateY(-3px) rotateX(3deg) translateZ(5px)}
.new:hover,.authbtn:hover{transform:perspective(500px) translateY(-2px) rotateX(2deg)}
.composer{position:relative;isolation:isolate}
.composer:before{content:"";position:absolute;inset:-1px;border-radius:inherit;padding:1px;background:conic-gradient(from var(--spin,0deg),#164d32,#9bffbf,#0d9b60,#164d32);-webkit-mask:linear-gradient(#fff 0 0) content-box,linear-gradient(#fff 0 0);-webkit-mask-composite:xor;mask-composite:exclude;opacity:.4;pointer-events:none;animation:borderSpin 12s linear infinite}
@keyframes borderSpin{to{--spin:360deg}}
@property --spin{syntax:"<angle>";inherits:false;initial-value:0deg}
@media(max-width:720px){.float-orb.one{width:95px;height:95px;right:3%;top:16%}.float-orb.two,.wire-cube{display:none}}
@media(prefers-reduced-motion:reduce){.float-orb,.wire-cube .cube,.composer:before{animation:none!important}}
</style></head><body><div id="stars"></div><div class="aurora"></div><div class="mouse-glow" id="mouseGlow"></div><canvas id="particleCanvas" aria-hidden="true"></canvas><div class="float-orb one"></div><div class="float-orb two"></div><div class="wire-cube" aria-hidden="true"><div class="cube"><i></i><i></i><i></i><i></i><i></i><i></i></div></div><div class="noise"></div><div class="layout"><aside class="side"><div class="brand">✦ <span>Mint AI</span></div><button class="new" id="new">＋ &nbsp; New chat</button><div class="section">Your conversations</div><div class="history" id="history"></div><div class="account"><div class="profile" id="profile">Not signed in</div><button class="authbtn" id="accountBtn">Sign in / Create account</button><div class="muted" style="margin:9px 4px">Your chats sync to your account.</div></div></aside><main class="main"><header class="top">✦ &nbsp; Mint AI <small>Secure personal workspace · Groq</small></header><section class="chat" id="chat"><div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Your ideas, amplified.</p></div></section></main></div><div class="composer-wrap"><form class="composer" id="form"><textarea id="prompt" rows="1" placeholder="Sign in to start chatting..." required></textarea><button class="send" id="send" aria-label="Send">↑</button></form><div class="disclaimer">AI can make mistakes. Verify important information.</div></div>
<div class="modal" id="modal"><div class="dialog"><button class="close" id="close">✕</button><h2 id="modalTitle">Welcome back</h2><p class="muted">Sign in to save and sync your conversations.</p><div class="muted" style="margin:14px 0 4px">Use your email and password</div><form id="authForm"><input id="name" placeholder="Your name (for sign up)" maxlength="80"><input id="email" type="email" placeholder="Email address" required><input id="password" type="password" placeholder="Password (at least 8 characters)" minlength="8" required><button class="authbtn primary" id="authSubmit">Sign in</button></form><button class="authbtn" id="toggleMode">Create a new account</button><p class="muted" id="authError"></p></div></div>
<script>
const $=id=>document.getElementById(id),chat=$('chat'),form=$('form'),promptBox=$('prompt'),send=$('send');let me=null,conversation=null,mode='login';
const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const glow=$('mouseGlow');
let pointerX=innerWidth/2,pointerY=innerHeight/2;
window.addEventListener('pointermove',e=>{pointerX=e.clientX;pointerY=e.clientY;glow.style.setProperty('--mx',pointerX+'px');glow.style.setProperty('--my',pointerY+'px')},{passive:true});
const canvas=$('particleCanvas'),ctx=canvas.getContext('2d');
let particles=[],raf=0,w=0,h=0,dpr=1;
function resizeParticles(){dpr=Math.min(devicePixelRatio||1,1.7);w=innerWidth;h=innerHeight;canvas.width=Math.floor(w*dpr);canvas.height=Math.floor(h*dpr);canvas.style.width=w+'px';canvas.style.height=h+'px';ctx.setTransform(dpr,0,0,dpr,0,0);const count=Math.min(85,Math.max(28,Math.floor(w*h/17000)));particles=Array.from({length:count},()=>({x:Math.random()*w,y:Math.random()*h,vx:(Math.random()-.5)*.34,vy:(Math.random()-.5)*.34,r:Math.random()*1.6+.5}))}
function drawParticles(){ctx.clearRect(0,0,w,h);for(const p of particles){const dx=pointerX-p.x,dy=pointerY-p.y,dist=Math.hypot(dx,dy);if(!reducedMotion&&dist<150){p.x-=dx/(dist||1)*.12;p.y-=dy/(dist||1)*.12}ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,Math.PI*2);ctx.fillStyle='rgba(116,255,177,.65)';ctx.fill();for(let j=0;j<particles.length;j++){const q=particles[j],d=Math.hypot(p.x-q.x,p.y-q.y);if(d<105){ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.strokeStyle='rgba(75,220,139,'+(1-d/105)*.13+')';ctx.lineWidth=.7;ctx.stroke()}}if(!reducedMotion){p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>w)p.vx*=-1;if(p.y<0||p.y>h)p.vy*=-1}}if(!reducedMotion)raf=requestAnimationFrame(drawParticles)}
resizeParticles();if(!reducedMotion)drawParticles();window.addEventListener('resize',()=>{cancelAnimationFrame(raf);resizeParticles();if(!reducedMotion)drawParticles()},{passive:true});

function add(role,text){$('welcome')?.remove();const row=document.createElement('div');row.className='msg '+role;const av=document.createElement('div');av.className='avatar';av.textContent=role==='user'?'You':'✦';const body=document.createElement('div');body.className='content';body.textContent=text;row.append(av,body);chat.append(row);window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'});return body}
function empty(){chat.innerHTML='<div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Your ideas, amplified.</p></div>'}
function showModal(){ $('modal').classList.add('show');$('authError').textContent=''}
function setUser(user){me=user;$('profile').textContent=user?user.name+' · '+user.email:'Not signed in';$('accountBtn').textContent=user?'Sign out':'Sign in / Create account';promptBox.placeholder=user?'Message Mint AI...':'Sign in to start chatting...';if(user)refreshHistory();else{$('history').innerHTML='';conversation=null;empty()}}
async function api(url,opts={}){const r=await fetch(url,{...opts,headers:{'Content-Type':'application/json',...(opts.headers||{})}});const d=await r.json().catch(()=>({}));if(!r.ok)throw new Error(d.detail||'Request failed');return d}
async function refreshHistory(){try{const d=await api('/api/conversations');$('history').innerHTML='';d.conversations.forEach(c=>{const b=document.createElement('button');b.textContent=c.title;b.className=c.id===conversation?'active':'';b.onclick=()=>openChat(c.id);b.title='Open conversation';$('history').append(b)})}catch(e){console.error(e)}}
async function openChat(id){conversation=id;empty();try{const d=await api('/api/history/'+id);d.messages.forEach(m=>add(m.role,m.content));refreshHistory()}catch(e){add('assistant','Could not load this conversation: '+e.message)}}
async function checkMe(){try{const d=await api('/api/auth/me');setUser(d.user)}catch(e){setUser(null)}}
$('new').onclick=()=>{if(!me){showModal();return}conversation=null;empty();refreshHistory()};
$('accountBtn').onclick=async()=>{if(me){await api('/api/auth/logout',{method:'POST'});setUser(null)}else showModal()};
$('close').onclick=()=>$('modal').classList.remove('show');
$('toggleMode').onclick=()=>{mode=mode==='login'?'register':'login';$('modalTitle').textContent=mode==='login'?'Welcome back':'Create your account';$('authSubmit').textContent=mode==='login'?'Sign in':'Create account';$('toggleMode').textContent=mode==='login'?'Create a new account':'I already have an account';$('name').style.display=mode==='login'?'none':'block';$('authError').textContent=''};
$('authForm').onsubmit=async e=>{e.preventDefault();$('authError').textContent='';try{const d=await api('/api/auth/'+(mode==='login'?'login':'register'),{method:'POST',body:JSON.stringify({email:$('email').value,password:$('password').value,name:$('name').value||null})});$('modal').classList.remove('show');setUser(d.user)}catch(err){$('authError').textContent=err.message}};
form.onsubmit=async e=>{e.preventDefault();if(!me){showModal();return}const message=promptBox.value.trim();if(!message)return;add('user',message);promptBox.value='';promptBox.style.height='auto';send.disabled=true;const target=add('assistant','Thinking…');try{const d=await api('/api/chat',{method:'POST',body:JSON.stringify({conversation_id:conversation,message})});conversation=d.conversation_id;target.textContent=d.reply;refreshHistory()}catch(err){target.textContent='Error: '+err.message}finally{send.disabled=false;promptBox.focus()}};
promptBox.addEventListener('input',()=>{promptBox.style.height='auto';promptBox.style.height=Math.min(promptBox.scrollHeight,180)+'px'});promptBox.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
$('toggleMode').click();mode='login';$('modalTitle').textContent='Welcome back';$('authSubmit').textContent='Sign in';$('toggleMode').textContent='Create a new account';$('name').style.display='none';
checkMe();
</script></body></html>"""
