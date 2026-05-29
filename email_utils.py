# neuroapp/email_utils.py
from django.core.mail import EmailMultiAlternatives
from django.template.loader import render_to_string
from django.utils.html import strip_tags
from django.conf import settings
import logging

logger = logging.getLogger(__name__)

def send_severe_result_email(record_type, record, username, user_role, user_email):
    """
    Send email notification for severe assessment results.

    Args:
        record_type : 'adhd', 'autism', or 'dyslexia'
        record      : The database record object
        username    : The user's username
        user_role   : 'parent' or 'teacher'
        user_email  : Recipient email address
    """

    should_send = False
    risk_level  = None

    # ── ADHD ──────────────────────────────────────────────────────────────────
    # Attention score: LOWER score = WORSE attention = higher ADHD risk.
    # Send email only for severe (score below 30).
    if record_type == 'adhd':
        if hasattr(record, 'score'):
            if record.score < 30:
                should_send = True
                risk_level  = "High"

    # ── AUTISM ────────────────────────────────────────────────────────────────
    # Send email only for severe prediction.
    elif record_type == 'autism':
        if hasattr(record, 'severity'):
            severity_lower = (record.severity or '').lower().strip()
            if severity_lower == 'severe':
                should_send = True

    # ── DYSLEXIA ──────────────────────────────────────────────────────────────
    # Send email for severe/high dyslexia indicators (matches classify_irregularity_level outputs).
    elif record_type == 'dyslexia':
        if hasattr(record, 'severity'):
            severity_lower = (record.severity or '').lower().strip()
            if severity_lower in ('severe', 'high'):
                should_send = True

    if not should_send:
        logger.info(f"Email not required for {record_type} record id={getattr(record, 'id', '?')}")
        return False

    try:
        # ── Build template context ────────────────────────────────────────────
        context = {
            'record'       : record,
            'username'     : username,
            'user_role'    : user_role,
            'dashboard_url': 'http://localhost:8000/reports/',
        }

        if record_type == 'adhd' and risk_level:
            context['risk_level'] = risk_level

        # ── Render email ──────────────────────────────────────────────────────
        template_name = f'emails/{record_type}_alert.html'
        html_content  = render_to_string(template_name, context)
        text_content  = strip_tags(html_content)

        subjects = {
            'adhd'    : f'🚨 Neurevo ADHD Alert: Assessment Result for {record.name}',
            'autism'  : f'🚨 Neurevo Autism Alert: Screening Result for {record.name}',
            'dyslexia': f'🚨 Neurevo Dyslexia Alert: Test Result for {record.name}',
        }
        subject = subjects.get(record_type, 'Neurevo Assessment Alert')

        email = EmailMultiAlternatives(
            subject    = subject,
            body       = text_content,
            from_email = settings.EMAIL_HOST_USER,
            to         = [user_email],
            reply_to   = ['support@neurorev.com'],
        )
        email.attach_alternative(html_content, "text/html")
        email.send()

        logger.info(f"✅ Email sent to {user_email} for {record_type} result (record id={getattr(record, 'id', '?')})")
        return True

    except Exception as e:
        logger.error(f"❌ Error sending email for {record_type}: {e}", exc_info=True)
        return False