"""Public policy and self-service deletion pages required by the store listing."""
from html import escape
import os
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router=APIRouter(prefix='/v1',include_in_schema=False)
STYLE='body{background:#0a0a0e;color:#e9e9ee;font:17px/1.6 system-ui;max-width:650px;margin:40px auto;padding:24px}a{color:#c5a0ff}input,button{font:inherit;display:block;padding:12px;margin:12px 0;max-width:100%;box-sizing:border-box}input{width:100%}button{background:#811aff;color:white;border:0;border-radius:10px}label{display:block}small{color:#aaa}button:disabled{opacity:.5}'

def page(title,body,script=''):
    return HTMLResponse(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · Vazam</title><style>{STYLE}</style><main><p>Vazam · who’s that voice?</p><h1>{title}</h1>{body}</main>{script}</html>',headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self' https://*.supabase.co; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"})

@router.get('/privacy',response_class=HTMLResponse)
def privacy():
    email=escape(os.getenv('VAZAM_SUPPORT_EMAIL',''))
    contact=f'<a href="mailto:{email}">{email}</a>' if email else 'During private testing, contact the person who invited you. Public support details must be configured before launch.'
    return page('Your audio & privacy',f'''<p>Vazam identifies experimental reference voices in programme audio. Updated 11 October 2026.</p>
<h2>Audio you choose to record</h2><p>Listen records up to 15 seconds. Stopping uploads the clip over HTTPS; Advanced → Review lets you choose when to upload. Query audio is not used for training or added to reference data. The server deletes recordings and separated audio after completion or cancellation. A worker sweeps abandoned files after 15 minutes while running. Operational job metadata/results expire after 24 hours.</p>
<h2>Discoveries and accounts</h2><p>History, favourites and feedback are stored on your phone without recordings. Anonymous authentication provides a guest identity and fair limits. Optional email sign-in uses Supabase. Account sync sends discovery metadata and feedback; guest history merges only when you choose. Sign-out removes account copies from your phone. Local artwork is cached for offline viewing and may be evicted by the operating system.</p>
<h2>Deletion and controls</h2><p>Delete individual discoveries or clear your library, then sync to remove them from other devices. Deletion tombstones retain an opaque record ID and timestamp to prevent stale devices restoring deleted results. Delete your account in Settings or through <a href="/v1/account-deletion">the account deletion page</a> to remove your identity, cloud library and feedback. Service backups may retain prior data until their configured retention expires; a restored deployment must replay deletion records before reopening sync.</p>
<h2>Service providers</h2><p>The Vazam host, its network providers and Supabase process connection information such as IP addresses to operate and protect the service. There are no advertising or analytics SDKs in the app. Metadata/artwork providers receive image requests. Revoke microphone permission in Android Settings. Avoid recording private conversations.</p><h2>Contact</h2><p>{contact}</p>''')

@router.get('/account-deletion',response_class=HTMLResponse)
def deletion():
    return page('Delete your Vazam account', '''<p>This permanently deletes your email account, synced discoveries and feedback. Guest-only history stays on its device; clear it in Library. You can also delete your account in the app’s Settings.</p>
<form id="email-form"><label for="email">Account email</label><input id="email" type="email" autocomplete="email" required><button id="send">Send verification code</button></form>
<form id="verify-form" hidden><label for="code">Code from your email</label><input id="code" inputmode="numeric" autocomplete="one-time-code" required><button>Verify account</button></form>
<button id="delete" hidden>Permanently delete account and cloud data</button><p id="status" role="status" aria-live="polite"></p><p><a href="/v1/privacy">Privacy information</a></p>''', '''<script>
let config,token,email;const status=document.getElementById('status');
async function request(url,options={}){const response=await fetch(url,options);const data=await response.json();if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:(data.msg||data.error_description||'Please try again.'));return data;}
document.getElementById('email-form').onsubmit=async event=>{event.preventDefault();const button=document.getElementById('send');button.disabled=true;try{config=await request('/v1/config');if(!config.accounts_enabled)throw Error('Email accounts are not enabled during this private test. Existing testers can clear local history in the app.');email=document.getElementById('email').value;await request(config.supabase_url+'/auth/v1/otp',{method:'POST',headers:{apikey:config.publishable_key,'Content-Type':'application/json'},body:JSON.stringify({email,create_user:false})});document.getElementById('verify-form').hidden=false;status.textContent='Check your email for a verification code.';}catch(error){status.textContent=error.message;}finally{button.disabled=false;}};
document.getElementById('verify-form').onsubmit=async event=>{event.preventDefault();try{const session=await request(config.supabase_url+'/auth/v1/verify',{method:'POST',headers:{apikey:config.publishable_key,'Content-Type':'application/json'},body:JSON.stringify({email,token:document.getElementById('code').value,type:'email'})});token=session.access_token;document.getElementById('delete').hidden=false;status.textContent='Account verified. Deletion cannot be undone.';}catch(error){status.textContent=error.message;}};
document.getElementById('delete').onclick=async event=>{if(!confirm('Permanently delete your Vazam account and cloud data?'))return;event.target.disabled=true;try{await request('/v1/account',{method:'DELETE',headers:{Authorization:'Bearer '+token}});token=null;document.querySelectorAll('form,button').forEach(node=>node.hidden=true);status.textContent='Your account and cloud data have been deleted.';}catch(error){status.textContent=error.message;event.target.disabled=false;}};
</script>''')
