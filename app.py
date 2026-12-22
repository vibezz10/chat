import os
import uuid
from contextlib import closing

import httpx
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

DATABASE_URL = os.environ["DATABASE_URL"]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

app = FastAPI(title="Chat AI")

def db():
    return psycopg.connect(DATABASE_URL, connect_timeout=10)

@app.on_event("startup")
def startup():
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id UUID NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user','assistant')),
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
        conn.commit()

class ChatRequest(BaseModel):
    conversation_id: uuid.UUID
    message: str = Field(min_length=1, max_length=12000)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

@app.get("/api/history/{conversation_id}")
def history(conversation_id: uuid.UUID):
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages WHERE conversation_id=%s ORDER BY id",
                (conversation_id,),
            )
            rows = cur.fetchall()
    return {"messages": [{"role": r[0], "content": r[1]} for r in rows]}

@app.post("/api/chat")
async def chat(payload: ChatRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="The AI service is not configured yet. Add GROQ_API_KEY in Render environment variables.")
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages WHERE conversation_id=%s ORDER BY id DESC LIMIT 20",
                (payload.conversation_id,),
            )
            previous = list(reversed(cur.fetchall()))
            cur.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s)",
                (payload.conversation_id, payload.message),
            )
        conn.commit()
    messages = [{"role": "system", "content": "You are a helpful, clear, friendly AI assistant. Give accurate answers and explain complex topics simply."}]
    messages.extend({"role": role, "content": content} for role, content in previous)
    messages.append({"role": "user", "content": payload.message})
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={"model": GROQ_MODEL, "messages": messages, "temperature": 0.7},
            )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"AI provider returned {exc.response.status_code}. Check the Groq API key and model configuration.") from exc
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Could not get a response from the AI provider.") from exc
    with closing(db()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'assistant', %s)",
                (payload.conversation_id, answer),
            )
        conn.commit()
    return {"reply": answer}

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Chat AI</title>
<style>
:root{color-scheme:dark;--bg:#090b10;--panel:#11151d;--line:#252b37;--muted:#929baa;--accent:#8b7cff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#f4f5f8;font:15px Inter,system-ui,Arial;min-height:100vh}
.layout{display:flex;min-height:100vh}.side{width:260px;background:#0d1017;border-right:1px solid var(--line);padding:22px;display:flex;flex-direction:column;gap:18px}
.brand{font-size:20px;font-weight:750;letter-spacing:-.5px}.brand span{color:#a99cff}.new{border:1px solid #343b4a;background:#171c26;color:white;padding:12px;border-radius:11px;text-align:left;cursor:pointer}
.hint{color:var(--muted);font-size:12px;line-height:1.6;margin-top:auto}.main{flex:1;display:flex;flex-direction:column;min-width:0}.top{height:66px;border-bottom:1px solid var(--line);display:flex;align-items:center;padding:0 28px;color:#c7ccd6;font-weight:600}
.chat{width:min(850px,100%);margin:0 auto;padding:32px 24px 150px;flex:1}.welcome{text-align:center;margin:13vh auto 40px}.orb{width:54px;height:54px;border-radius:18px;background:linear-gradient(135deg,#7866ff,#bd83ff);display:grid;place-items:center;margin:0 auto 22px;font-size:24px;box-shadow:0 10px 50px #7966ff44}.welcome h1{font-size:32px;letter-spacing:-1px;margin:0 0 10px}.welcome p{color:var(--muted);margin:0}
.msg{display:flex;gap:14px;margin:26px 0;line-height:1.7;white-space:pre-wrap;overflow-wrap:anywhere}.avatar{width:30px;height:30px;flex:0 0 30px;border-radius:10px;background:#272d3a;display:grid;place-items:center;font-size:13px}.assistant .avatar{background:#6e5ce7}.content{padding-top:2px;max-width:100%}
.composer-wrap{position:fixed;bottom:0;left:260px;right:0;padding:25px 24px 18px;background:linear-gradient(transparent,var(--bg) 24%)}.composer{width:min(800px,100%);margin:auto;border:1px solid #343b49;background:#151a24;border-radius:17px;padding:12px;display:flex;gap:10px;align-items:end;box-shadow:0 12px 50px #0008}.composer textarea{resize:none;flex:1;background:transparent;border:0;outline:0;color:white;font:inherit;line-height:1.5;max-height:180px;padding:7px}.send{width:40px;height:40px;border:0;border-radius:12px;background:#8877ff;color:white;font-size:18px;cursor:pointer}.send:disabled{opacity:.45;cursor:wait}.disclaimer{text-align:center;color:#717989;font-size:11px;margin:10px auto 0}
@media(max-width:700px){.side{width:65px;padding:16px 9px;align-items:center}.brand{font-size:0}.brand:first-letter{font-size:20px}.new{font-size:0;width:44px;text-align:center;padding:12px}.new:after{content:'+';font-size:20px}.hint{display:none}.composer-wrap{left:65px;padding:15px 10px}.top{padding:0 16px}.chat{padding:24px 15px 140px}.welcome h1{font-size:26px}}
</style></head><body><div class="layout"><aside class="side"><div class="brand">✦ <span>Chat AI</span></div><button class="new" id="new">＋ &nbsp; New chat</button><div class="hint">Your conversations are stored securely in the connected database. Avoid sharing sensitive personal information.</div></aside><main class="main"><header class="top">Chat AI <span style="margin-left:auto;color:#8f96a5;font-size:12px">Powered by Groq</span></header><section class="chat" id="chat"><div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Ask a question, explore an idea, or get something done.</p></div></section></main></div><div class="composer-wrap"><form class="composer" id="form"><textarea id="prompt" rows="1" placeholder="Message Chat AI..." required></textarea><button class="send" id="send" aria-label="Send">↑</button></form><div class="disclaimer">AI can make mistakes. Verify important information.</div></div>
<script>
const chat=document.getElementById('chat'),form=document.getElementById('form'),promptBox=document.getElementById('prompt'),send=document.getElementById('send'),welcome=document.getElementById('welcome');
let conversation=localStorage.getItem('chat_ai_conversation')||crypto.randomUUID();localStorage.setItem('chat_ai_conversation',conversation);
function add(role,text){welcome?.remove();const row=document.createElement('div');row.className='msg '+role;const av=document.createElement('div');av.className='avatar';av.textContent=role==='user'?'You':'✦';const body=document.createElement('div');body.className='content';body.textContent=text;row.append(av,body);chat.append(row);window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'});return body}
async function load(){try{const r=await fetch('/api/history/'+conversation);if(!r.ok)return;const d=await r.json();d.messages.forEach(m=>add(m.role,m.content))}catch(e){}}
form.addEventListener('submit',async e=>{e.preventDefault();const message=promptBox.value.trim();if(!message)return;add('user',message);promptBox.value='';promptBox.style.height='auto';send.disabled=true;const target=add('assistant','Thinking…');try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({conversation_id:conversation,message})});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Request failed');target.textContent=d.reply}catch(err){target.textContent='Error: '+err.message}finally{send.disabled=false;promptBox.focus()}});
promptBox.addEventListener('input',()=>{promptBox.style.height='auto';promptBox.style.height=Math.min(promptBox.scrollHeight,180)+'px'});promptBox.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
document.getElementById('new').onclick=()=>{conversation=crypto.randomUUID();localStorage.setItem('chat_ai_conversation',conversation);chat.innerHTML='<div class="welcome" id="welcome"><div class="orb">✦</div><h1>What can I help with?</h1><p>Ask a question, explore an idea, or get something done.</p></div>';};load();
</script></body></html>"""
