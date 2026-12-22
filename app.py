import os, uuid, hmac, hashlib, secrets, time
from contextlib import closing
from urllib.parse import urlencode

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel, Field

DATABASE_URL = os.environ["DATABASE_URL"]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
APP_SECRET = os.environ["APP_SECRET"]
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
APP_BASE_URL = os.getenv("APP_BASE_URL", "").rstrip("/")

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

@app.get("/auth/google")
def google_login(request: Request):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET or not APP_BASE_URL:
        raise HTTPException(503, "Google sign-in is not configured yet. Add Google OAuth credentials in Render.")
    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    params = {"client_id":GOOGLE_CLIENT_ID,"redirect_uri":APP_BASE_URL+"/auth/google/callback","response_type":"code","scope":"openid email profile","state":state,"prompt":"select_account"}
    return RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?"+urlencode(params))

@app.get("/auth/google/callback")
async def google_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    if error or not code or not state or not hmac.compare_digest(state, request.session.pop("oauth_state","")):
        raise HTTPException(400, "Google sign-in was cancelled or could not be verified.")
    redirect_uri = APP_BASE_URL+"/auth/google/callback"
    async with httpx.AsyncClient(timeout=20) as client:
        token_res = await client.post("https://oauth2.googleapis.com/token", data={"code":code,"client_id":GOOGLE_CLIENT_ID,"client_secret":GOOGLE_CLIENT_SECRET,"redirect_uri":redirect_uri,"grant_type":"authorization_code"})
        if token_res.is_error:
            raise HTTPException(400, "Google could not complete sign-in. Check OAuth settings.")
        access_token = token_res.json().get("access_token")
        profile_res = await client.get("https://www.googleapis.com/oauth2/v2/userinfo", headers={"Authorization":"Bearer "+access_token})
        if profile_res.is_error:
            raise HTTPException(400, "Could not read your Google account.")
        profile = profile_res.json()
    email = (profile.get("email") or "").lower()
    if not email or not profile.get("verified_email"):
        raise HTTPException(400, "Google account email is not verified.")
    google_sub = profile.get("id")
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE google_sub=%s OR email=%s", (google_sub,email))
            row = cur.fetchone()
            if row:
                user_id = row[0]
                cur.execute("UPDATE users SET google_sub=%s,name=%s WHERE id=%s", (google_sub,profile.get("name") or email.split("@")[0],user_id))
            else:
                user_id = uuid.uuid4()
                cur.execute("INSERT INTO users(id,email,name,google_sub) VALUES(%s,%s,%s,%s)", (user_id,email,profile.get("name") or email.split("@")[0],google_sub))
        conn.commit()
    request.session.clear()
    request.session["user_id"] = str(user_id)
    return RedirectResponse("/")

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
:root{color-scheme:dark;--bg:#080914;--panel:rgba(17,20,39,.82);--line:rgba(159,151,255,.18);--muted:#969bb4;--accent:#9b8cff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#f5f4ff;font:15px Inter,system-ui,Arial;min-height:100vh;overflow-x:hidden}
#stars{position:fixed;inset:0;z-index:-3;background:radial-gradient(ellipse at 50% 0%,#25205b 0%,transparent 48%),radial-gradient(ellipse at 90% 80%,#24143c 0%,transparent 35%),#080914}
.aurora{position:fixed;width:55vw;height:55vw;filter:blur(85px);opacity:.23;border-radius:50%;z-index:-2;pointer-events:none;animation:float 18s ease-in-out infinite alternate;background:conic-gradient(from 90deg,#7164ff,#e16dff,#2aa9c9,#7164ff);top:-22vw;left:30vw}
@keyframes float{to{transform:translate3d(12vw,24vh,0) rotate(120deg) scale(1.25)}}@keyframes bob{50%{transform:translateY(-13px) rotateY(18deg) rotateX(-10deg)}}@keyframes pulse{50%{box-shadow:0 0 65px #8c70ff99,0 0 120px #8c70ff33}}
.layout{display:flex;min-height:100vh}.side{width:280px;background:rgba(9,10,24,.82);backdrop-filter:blur(22px);border-right:1px solid var(--line);padding:20px 16px;display:flex;flex-direction:column;gap:15px;z-index:2}
.brand{font-size:20px;font-weight:800;letter-spacing:-.6px;padding:5px 8px}.brand span{background:linear-gradient(90deg,#b9aaff,#73d9ed);background-clip:text;color:transparent}
.new,.authbtn,.history button{border:1px solid var(--line);background:rgba(255,255,255,.045);color:white;padding:11px 13px;border-radius:12px;cursor:pointer;text-align:left;transition:.2s}.new:hover,.authbtn:hover,.history button:hover{background:#8270ff25;transform:translateY(-2px)}
.section{font-size:11px;color:#858ba8;text-transform:uppercase;letter-spacing:1.5px;padding:8px 9px 0}.history{display:flex;flex-direction:column;gap:6px;overflow:auto;max-height:48vh}.history button{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:9px 11px}.history button.active{border-color:#9584ff88;background:#8c7aff20}
.account{margin-top:auto;border-top:1px solid var(--line);padding-top:14px}.profile{font-size:13px;color:#d9d6ef;margin:8px 4px}.authbtn{width:100%;text-align:center;margin-top:7px}.muted{color:var(--muted);font-size:12px}
.main{flex:1;display:flex;flex-direction:column;min-width:0}.top{height:64px;border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 28px;color:#d9d7ef;backdrop-filter:blur(15px)}.top small{margin-left:auto;color:#9298b5}
.chat{width:min(850px,100%);margin:0 auto;padding:30px 24px 150px;flex:1}.welcome{text-align:center;margin:11vh auto 38px}.orb{width:82px;height:82px;border-radius:27px;background:linear-gradient(145deg,#b7a5ff,#6752d8 55%,#3cb9d0);display:grid;place-items:center;margin:0 auto 25px;font-size:35px;transform-style:preserve-3d;animation:bob 6s ease-in-out infinite,pulse 4s ease-in-out infinite;box-shadow:0 20px 60px #806bff66}.welcome h1{font-size:clamp(27px,4vw,39px);letter-spacing:-1.5px;margin:0 0 10px}.welcome p{color:var(--muted)}
.msg{display:flex;gap:14px;margin:25px 0;line-height:1.75;white-space:pre-wrap;overflow-wrap:anywhere;animation:appear .3s ease}.avatar{width:32px;height:32px;flex:0 0 32px;border-radius:11px;background:#292c47;display:grid;place-items:center}.assistant .avatar{background:linear-gradient(140deg,#806eff,#43b5cf)}@keyframes appear{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.content{padding-top:2px;max-width:100%}.composer-wrap{position:fixed;bottom:0;left:280px;right:0;padding:24px;background:linear-gradient(transparent,#080914 30%)}.composer{width:min(800px,100%);margin:auto;border:1px solid #7770b955;background:rgba(22,23,47,.88);backdrop-filter:blur(22px);border-radius:18px;padding:12px;display:flex;gap:10px;align-items:end;box-shadow:0 18px 70px #0008,0 0 35px #7867ff12}.composer textarea{resize:none;flex:1;background:transparent;border:0;outline:0;color:white;font:inherit;line-height:1.5;max-height:180px;padding:7px}.send{width:42px;height:42px;border:0;border-radius:13px;background:linear-gradient(135deg,#a38fff,#6555dc);color:white;font-size:20px;cursor:pointer}.send:disabled{opacity:.45}.disclaimer{text-align:center;color:#747a98;font-size:11px;margin:10px auto 0}
.modal{position:fixed;inset:0;background:#050611bb;backdrop-filter:blur(12px);display:none;place-items:center;z-index:10;padding:18px}.modal.show{display:grid}.dialog{width:min(420px,100%);background:#15162c;border:1px solid #8174cf55;border-radius:22px;padding:25px;box-shadow:0 25px 100px #000b}.dialog h2{margin:0 0 6px}.dialog input{width:100%;margin-top:12px;background:#0c0e20;border:1px solid #343653;border-radius:11px;padding:13px;color:white;outline:none}.dialog button{width:100%;margin-top:12px}.primary{background:linear-gradient(120deg,#8976ff,#5b50c9);border:0;color:white;text-align:center}.google{background:#fff;color:#222;text-align:center;border:0}.close{float:right;background:none;border:0;color:#bbb;width:auto!important;margin:0!important;padding:0!important}
@media(max-width:720px){.side{width:74px;padding:15px 8px}.brand{font-size:0}.brand:first-letter{font-size:20px}.new{font-size:0;text-align:center;padding:12px}.new:after{content:'+';font-size:20px}.section,.history,.account .profile,.account .muted{display:none}.account{padding-top:8px}.authbtn{font-size:0;padding:10px}.authbtn:after{content:'Sign in';font-size:11px}.composer-wrap{left:74px;padding:12px}.top{padding:0 15px}.chat{padding:22px 14px 135px}}
</style></head><body><div id="stars"></div><div class="aurora"></div><div class="layout"><aside class="side"><div class="brand">✦ <span>Mint AI</span></div><button class="new" id="new">＋ &nbsp; New chat</button><div class="section">Your conversations</div><div class="history" id="history"></div><div class="account"><div class="profile" id="profile">Not signed in</div><button class="authbtn" id="accountBtn">Sign in / Create account</button><div class="muted" style="margin:9px 4px">Your chats sync to your account.</div></div></aside><main class="main"><header class="top">✦ &nbsp; Mint AI <small>Secure personal workspace · Groq</small></header><section class="chat" id="chat"><div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Your ideas, amplified.</p></div></section></main></div><div class="composer-wrap"><form class="composer" id="form"><textarea id="prompt" rows="1" placeholder="Sign in to start chatting..." required></textarea><button class="send" id="send" aria-label="Send">↑</button></form><div class="disclaimer">AI can make mistakes. Verify important information.</div></div>
<div class="modal" id="modal"><div class="dialog"><button class="close" id="close">✕</button><h2 id="modalTitle">Welcome back</h2><p class="muted">Sign in to save and sync your conversations.</p><button class="authbtn google" id="google">Continue with Google</button><div class="muted" style="text-align:center;margin-top:14px">or use email</div><form id="authForm"><input id="name" placeholder="Your name (for sign up)" maxlength="80"><input id="email" type="email" placeholder="Email address" required><input id="password" type="password" placeholder="Password (at least 8 characters)" minlength="8" required><button class="authbtn primary" id="authSubmit">Sign in</button></form><button class="authbtn" id="toggleMode">Create a new account</button><p class="muted" id="authError"></p></div></div>
<script>
const $=id=>document.getElementById(id),chat=$('chat'),form=$('form'),promptBox=$('prompt'),send=$('send');let me=null,conversation=null,mode='login';
function add(role,text){$('welcome')?.remove();const row=document.createElement('div');row.className='msg '+role;const av=document.createElement('div');av.className='avatar';av.textContent=role==='user'?'You':'✦';const body=document.createElement('div');body.className='content';body.textContent=text;row.append(av,body);chat.append(row);window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'});return body}
function empty(){chat.innerHTML='<div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Your ideas, amplified.</p></div>'}
function showModal(){ $('modal').classList.add('show');$('authError').textContent=''}
function setUser(user){me=user;$('profile').textContent=user?user.name+' · '+user.email:'Not signed in';$('accountBtn').textContent=user?'Sign out':'Sign in / Create account';promptBox.placeholder=user?'Message Chat AI...':'Sign in to start chatting...';if(user)refreshHistory();else{$('history').innerHTML='';conversation=null;empty()}}
async function api(url,opts={}){const r=await fetch(url,{...opts,headers:{'Content-Type':'application/json',...(opts.headers||{})}});const d=await r.json().catch(()=>({}));if(!r.ok)throw new Error(d.detail||'Request failed');return d}
async function refreshHistory(){try{const d=await api('/api/conversations');$('history').innerHTML='';d.conversations.forEach(c=>{const b=document.createElement('button');b.textContent=c.title;b.className=c.id===conversation?'active':'';b.onclick=()=>openChat(c.id);b.title='Open conversation';$('history').append(b)})}catch(e){console.error(e)}}
async function openChat(id){conversation=id;empty();try{const d=await api('/api/history/'+id);d.messages.forEach(m=>add(m.role,m.content));refreshHistory()}catch(e){add('assistant','Could not load this conversation: '+e.message)}}
async function checkMe(){try{const d=await api('/api/auth/me');setUser(d.user)}catch(e){setUser(null)}}
$('new').onclick=()=>{if(!me){showModal();return}conversation=null;empty();refreshHistory()};
$('accountBtn').onclick=async()=>{if(me){await api('/api/auth/logout',{method:'POST'});setUser(null)}else showModal()};
$('close').onclick=()=>$('modal').classList.remove('show');
$('google').onclick=()=>location.href='/auth/google';
$('toggleMode').onclick=()=>{mode=mode==='login'?'register':'login';$('modalTitle').textContent=mode==='login'?'Welcome back':'Create your account';$('authSubmit').textContent=mode==='login'?'Sign in':'Create account';$('toggleMode').textContent=mode==='login'?'Create a new account':'I already have an account';$('name').style.display=mode==='login'?'none':'block';$('authError').textContent=''};
$('authForm').onsubmit=async e=>{e.preventDefault();$('authError').textContent='';try{const d=await api('/api/auth/'+(mode==='login'?'login':'register'),{method:'POST',body:JSON.stringify({email:$('email').value,password:$('password').value,name:$('name').value||null})});$('modal').classList.remove('show');setUser(d.user)}catch(err){$('authError').textContent=err.message}};
form.onsubmit=async e=>{e.preventDefault();if(!me){showModal();return}const message=promptBox.value.trim();if(!message)return;add('user',message);promptBox.value='';promptBox.style.height='auto';send.disabled=true;const target=add('assistant','Thinking…');try{const d=await api('/api/chat',{method:'POST',body:JSON.stringify({conversation_id:conversation,message})});conversation=d.conversation_id;target.textContent=d.reply;refreshHistory()}catch(err){target.textContent='Error: '+err.message}finally{send.disabled=false;promptBox.focus()}};
promptBox.addEventListener('input',()=>{promptBox.style.height='auto';promptBox.style.height=Math.min(promptBox.scrollHeight,180)+'px'});promptBox.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
$('toggleMode').click();mode='login';$('modalTitle').textContent='Welcome back';$('authSubmit').textContent='Sign in';$('toggleMode').textContent='Create a new account';$('name').style.display='none';
checkMe();
</script></body></html>"""
