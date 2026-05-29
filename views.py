from django.shortcuts import render, redirect
from django.http import JsonResponse, StreamingHttpResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.cache import never_cache
from django.contrib import messages
from django.views.decorators.csrf import csrf_protect
from django.views.decorators import gzip
from django.utils import timezone
import json
import base64
import numpy as np
import cv2
import time
import logging
from .adhd_logic import ADHDTracker
from .autism_logic import AutismScreening
from .dyslexia_logic import analyze_dyslexia_text
from .text_generator import generate_dyslexia_test_sentence
from .models import *
from django.db.models import Count, Avg, Max, Min
from django.core.mail import EmailMessage, send_mail, EmailMultiAlternatives
from .email_utils import send_severe_result_email


# Global tracker instances
_autism_tracker = None
_tracker        = None

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# AUTH VIEWS
# ──────────────────────────────────────────────────────────────────────────────

def login_page(request):
    return render(request, 'login.html')


@csrf_protect
def signin(request):
    if request.method == 'POST':
        username_or_email = request.POST.get('username_or_email', '').strip().lower()
        password          = request.POST.get('password', '')

        if not username_or_email or not password:
            messages.error(request, 'Please fill in all fields')
            return render(request, 'login.html')

        try:
            user = users.objects.filter(
                models.Q(username__iexact=username_or_email) |
                models.Q(email__iexact=username_or_email)
            ).first()

            if user:
                if user.password == password:
                    request.session['user_id']  = user.id
                    request.session['username'] = user.username
                    request.session['email']    = user.email
                    request.session['role']     = user.role
                    return redirect('home')
                else:
                    messages.error(request, 'Invalid password')
            else:
                messages.error(request, 'User not found')

        except Exception as e:
            messages.error(request, f'An error occurred: {str(e)}')

        return render(request, 'login.html')

    return render(request, 'login.html')


def logout(request):
    request.session.flush()
    messages.success(request, 'You have been logged out successfully.')
    return redirect('home')


@never_cache
def register_page(request):
    return render(request, 'register.html')


@csrf_protect
def signup(request):
    if request.method == 'POST':
        username         = request.POST.get('username', '').strip()
        email            = request.POST.get('email', '').strip()
        password         = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')
        role             = request.POST.get('role', '')

        form_data = {
            'username': username,
            'email'   : email,
            'role'    : role,
            'terms'   : request.POST.get('terms') == 'on'
        }

        errors = []

        if users.objects.filter(username=username).exists():
            errors.append('Username already exists. Please choose a different one.')
        if users.objects.filter(email=email).exists():
            errors.append('Email already registered. Please use a different email or try logging in.')
        if len(username) < 3:
            errors.append('Username must be at least 3 characters long.')
        elif len(username) > 50:
            errors.append('Username cannot exceed 50 characters.')
        if '@' not in email or '.' not in email:
            errors.append('Please enter a valid email address.')
        if len(password) < 8:
            errors.append('Password must be at least 8 characters long.')
        if password != confirm_password:
            errors.append('Passwords do not match.')
        if role not in ['parent', 'teacher']:
            errors.append('Please select a valid role (Parent or Teacher).')
        if not request.POST.get('terms'):
            errors.append('You must agree to the Terms of Service and Privacy Policy.')

        if errors:
            for error in errors:
                messages.error(request, error)
            return render(request, 'register_page.html', {'form_data': form_data})

        try:
            new_user = users.objects.create(
                username=username,
                email=email,
                password=password,
                role=role
            )
            new_user.save()
            messages.success(request, 'Account created successfully! You can now sign in.')
            return redirect('login_page')

        except Exception as e:
            messages.error(request, f'An error occurred: {str(e)}')
            return render(request, 'register_page.html', {'form_data': form_data})

    return render(request, 'register_page.html')


# ──────────────────────────────────────────────────────────────────────────────
# GENERAL PAGES
# ──────────────────────────────────────────────────────────────────────────────

@never_cache
def dashboard(request):
    return render(request, 'parent_dashboard.html')


def home(request):
    if 'role' in request.session:
        return render(request, 'home.html', {'role': request.session['role']})
    return render(request, 'home.html')


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: safe email dispatch
# All threshold / severity decisions live in email_utils — views just call this.
# ──────────────────────────────────────────────────────────────────────────────

def _try_send_email(record_type, record, request):
    """Look up the logged-in user's email and call send_severe_result_email."""
    try:
        user_obj = users.objects.filter(username=request.session.get('username', '')).first()
        email    = user_obj.email if user_obj else request.session.get('email', '')
        if not email:
            logger.warning(f"No email found for user when sending {record_type} alert")
            return
        send_severe_result_email(
            record_type=record_type,
            record=record,
            username=request.session.get('username', ''),
            user_role=request.session.get('role', ''),
            user_email=email,
        )
    except Exception as e:
        logger.error(f"Error sending {record_type} alert email: {e}", exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# DYSLEXIA
# ──────────────────────────────────────────────────────────────────────────────

def _get_default_analysis_results():
    """Return a safe default analysis result structure when analysis fails."""
    return {
        'severity': 'Unknown',
        'scores': {
            'irregularity_score': 0,
        },
        'error_analysis': {
            'error_counts': {
                'spelling_error'   : 0,
                'phonetic_confusion': 0,
                'letter_reversal'  : 0,
                'word_order_error' : 0,
                'spacing_error'    : 0,
            },
            'spacing_error_count': 0,
        },
    }


def dyslexia_test(request):
    if 'role' in request.session:
        return render(request, 'dyslexia_test.html')
    messages.error(request, 'You must be signed in to access this page.')
    return redirect('home')


@csrf_exempt
def start_dyslexia_test(request):
    """Handle dyslexia test start and generate test sentence."""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            name = data.get('name', '').strip()
            age  = data.get('age', '')

            if not name or not age:
                return JsonResponse({'success': False, 'error': 'Please fill all required fields'})

            try:
                age = int(age)
                if age < 6 or age > 12:
                    return JsonResponse({'success': False, 'error': 'Age must be between 6 and 12 years'})
            except ValueError:
                return JsonResponse({'success': False, 'error': 'Invalid age format'})

            request.session['dyslexia_user_name'] = name
            request.session['dyslexia_user_age']  = age

            sentence = generate_dyslexia_test_sentence()
            request.session['dyslexia_test_sentence'] = sentence

            return JsonResponse({
                'success' : True,
                'sentence': sentence,
                'message' : 'Test ready. You have 40 seconds to type the sentence.'
            })

        except Exception as e:
            logger.error(f"Error starting dyslexia test: {e}")
            return JsonResponse({'success': False, 'error': f'Error starting test: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


@csrf_exempt
def process_dyslexia_test(request):
    """Process completed dyslexia test."""
    if request.method == 'POST':
        try:
            data          = json.loads(request.body)
            name          = data.get('name', '')
            age           = data.get('age', 0)
            original_text = data.get('original_text', '')
            user_text     = data.get('user_text', '')
            time_taken    = float(data.get('time_taken', 0))

            if not all([name, age, original_text, user_text]):
                return JsonResponse({'success': False, 'error': 'Missing test data'})

            # Always start with a safe default so the variable is never unbound
            analysis_results = _get_default_analysis_results()
            try:
                result = analyze_dyslexia_text(
                    original_text=original_text,
                    user_text=user_text,
                    age=age,
                    time_taken=time_taken
                )
                if result is not None:
                    analysis_results = result
            except Exception as analysis_error:
                logger.error(f"Error in dyslexia analysis: {analysis_error}")

            # Ensure required keys exist (defence against partial results)
            if 'error_analysis' not in analysis_results:
                analysis_results['error_analysis'] = {}
            if 'error_counts' not in analysis_results['error_analysis']:
                analysis_results['error_analysis']['error_counts'] = {
                    'spelling_error'   : 0,
                    'phonetic_confusion': 0,
                    'letter_reversal'  : 0,
                    'word_order_error' : 0,
                    'spacing_error'    : 0,
                }
            if 'scores' not in analysis_results:
                analysis_results['scores'] = {'irregularity_score': 0}

            # Save to database
            record = None
            try:
                error_counts = analysis_results['error_analysis']['error_counts']
                record = dyslexia_records.objects.create(
                    name                = name,
                    age                 = age,
                    original_text       = original_text,
                    user_text           = user_text,
                    time_taken          = time_taken,
                    spelling_errors     = error_counts.get('spelling_error', 0),
                    phonetic_confusions = error_counts.get('phonetic_confusion', 0),
                    letter_reversals    = error_counts.get('letter_reversal', 0),
                    word_order_errors   = error_counts.get('word_order_error', 0),
                    spacing_errors      = analysis_results['error_analysis'].get('spacing_error_count', 0),
                    irregularity_score  = analysis_results['scores'].get('irregularity_score', 0),
                    severity            = analysis_results.get('severity', 'Unknown'),
                    date                = timezone.now(),
                    user                = request.session['username'],
                )
                analysis_results['record_id'] = record.id
                logger.info(f"Dyslexia record saved. ID: {record.id}")
            except Exception as db_error:
                logger.error(f"Error saving dyslexia record: {db_error}")
                analysis_results['record_id'] = None

            # Send alert email — email_utils decides if threshold is met
            if record is not None:
                _try_send_email('dyslexia', record, request)

            analysis_results['name']         = name
            analysis_results['age']          = age
            analysis_results['time_taken']   = time_taken
            analysis_results['error_counts'] = analysis_results['error_analysis']['error_counts']

            for key in ['dyslexia_user_name', 'dyslexia_user_age', 'dyslexia_test_sentence']:
                request.session.pop(key, None)

            return JsonResponse({'success': True, 'results': analysis_results})

        except Exception as e:
            logger.error(f"Error processing dyslexia test: {e}", exc_info=True)
            return JsonResponse({'success': False, 'error': f'Error processing test: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


def get_recommendation(severity):
    recommendations = {
        "Normal"  : "No significant indicators of dyslexia. Continue regular reading and writing practice.",
        "Mild"    : "Minor irregularities detected. Monitor progress and provide additional reading support.",
        "Moderate": "Moderate indicators detected. Consider professional assessment and structured literacy intervention.",
        "High"    : "Significant indicators detected. Strongly recommend comprehensive evaluation by a specialist.",
        "Severe"  : "Significant indicators detected. Strongly recommend comprehensive evaluation by a specialist.",
    }
    return recommendations.get(severity, "Consult with an educational specialist.")


# ──────────────────────────────────────────────────────────────────────────────
# AUTISM
# ──────────────────────────────────────────────────────────────────────────────

def autism_test(request):
    if 'role' in request.session:
        return render(request, 'autism_test.html')
    messages.error(request, 'You must be signed in to access this page.')
    return redirect('home')


@csrf_exempt
def start_autism_test(request):
    """Handle form submission and start autism test."""
    if request.method == 'POST':
        try:
            data    = json.loads(request.body)
            name    = data.get('name', '').strip()
            age     = data.get('age', '')
            gender  = data.get('gender', '').lower()
            jundice = data.get('jundice', '').lower()
            austim  = data.get('austim', '').lower()
            consent = data.get('consent', False)

            if not all([name, age, gender, jundice, austim]):
                return JsonResponse({'success': False, 'error': 'Please fill all required fields'})
            if not consent:
                return JsonResponse({'success': False, 'error': 'Please provide consent to continue'})

            try:
                age = int(age)
                if age < 6 or age > 12:
                    return JsonResponse({'success': False, 'error': 'Age must be between 6 and 12 years'})
            except ValueError:
                return JsonResponse({'success': False, 'error': 'Invalid age format'})

            if gender not in ['m', 'f']:
                return JsonResponse({'success': False, 'error': 'Invalid gender selection'})
            if jundice not in ['yes', 'no'] or austim not in ['yes', 'no']:
                return JsonResponse({'success': False, 'error': 'Invalid selection for medical history fields'})

            request.session['autism_user_name']    = name
            request.session['autism_user_age']     = age
            request.session['autism_user_gender']  = gender
            request.session['autism_user_jundice'] = jundice
            request.session['autism_user_austim']  = austim

            global _autism_tracker
            _autism_tracker = AutismScreening(
                age=age, gender=gender, jundice=jundice, austim=austim, name=name
            )

            return JsonResponse({'success': True, 'message': 'Autism screening started successfully', 'test_duration': 30})

        except Exception as e:
            logger.error(f"Error starting autism test: {e}")
            return JsonResponse({'success': False, 'error': f'Error starting test: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


@csrf_exempt
def process_autism_frame(request):
    """Process individual video frames for autism screening."""
    global _autism_tracker

    if request.method == 'POST':
        try:
            data       = json.loads(request.body)
            frame_data = data.get('frame', '')

            if not frame_data or not _autism_tracker:
                return JsonResponse({'success': False, 'error': 'No frame data or tracker not initialized'})

            try:
                image_data = base64.b64decode(frame_data.split(',')[1])
                np_arr     = np.frombuffer(image_data, np.uint8)
                frame      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if frame is None:
                    return JsonResponse({'success': False, 'error': 'Failed to decode image'})
            except Exception as e:
                logger.error(f"Image decoding error: {e}")
                return JsonResponse({'success': False, 'error': 'Invalid image data'})

            try:
                metrics = _autism_tracker.process_frame(frame)
                return JsonResponse({'success': True, 'metrics': metrics})
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
                return JsonResponse({'success': False, 'error': f'Frame processing failed: {str(e)}'})

        except Exception as e:
            logger.error(f"Error processing autism frame: {e}")
            return JsonResponse({'success': False, 'error': f'Processing error: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


@csrf_exempt
def get_autism_results(request):
    """Get final results after autism test completion."""
    global _autism_tracker

    if not _autism_tracker:
        return JsonResponse({'success': False, 'error': 'No test in progress'})

    try:
        results = _autism_tracker.get_final_results()

        name    = request.session.get('autism_user_name', 'Unknown')
        age     = request.session.get('autism_user_age', 0)
        gender  = request.session.get('autism_user_gender', '')
        jundice = request.session.get('autism_user_jundice', '')
        austim  = request.session.get('autism_user_austim', '')

        gender_display = 'Male' if gender == 'm' else 'Female'

        record = autism_records.objects.create(
            name       = name,
            age        = age,
            gender     = gender_display,
            jundice    = jundice.capitalize(),
            austim     = austim.capitalize(),
            a1_score   = results['behavioral_scores']['a1_score'],
            a2_score   = results['behavioral_scores']['a2_score'],
            a3_score   = results['behavioral_scores']['a3_score'],
            prediction = results['prediction'],
            severity   = results['prediction'],
            user       = request.session['username'],
        )

        # Send alert email — email_utils decides if threshold is met
        _try_send_email('autism', record, request)

        result_data = {
            'success': True,
            'result' : {
                'name'             : name,
                'age'              : age,
                'gender'           : gender_display,
                'jundice'          : jundice.capitalize(),
                'austim'           : austim.capitalize(),
                'behavioral_scores': results['behavioral_scores'],
                'prediction'       : results['prediction'],
                'has_autism'       : results['has_autism'],
                'test_duration'    : results['test_duration'],
                'total_frames'     : results['total_frames'],
                'recommendation'   : results['recommendation'],
                'record_id'        : record.id,
                'test_date'        : time.strftime('%Y-%m-%d %H:%M:%S'),
            }
        }

        _autism_tracker = None
        for key in ['autism_user_name', 'autism_user_age', 'autism_user_gender',
                    'autism_user_jundice', 'autism_user_austim']:
            request.session.pop(key, None)

        return JsonResponse(result_data)

    except Exception as e:
        logger.error(f"Error getting autism results: {e}")
        return JsonResponse({'success': False, 'error': f'Error generating results: {str(e)}'})


@csrf_exempt
def reset_autism_test(request):
    """Reset the autism test."""
    global _autism_tracker
    _autism_tracker = None
    for key in ['autism_user_name', 'autism_user_age', 'autism_user_gender',
                'autism_user_jundice', 'autism_user_austim']:
        request.session.pop(key, None)
    return JsonResponse({'success': True, 'message': 'Test reset successfully'})


# ──────────────────────────────────────────────────────────────────────────────
# ADHD
# ──────────────────────────────────────────────────────────────────────────────

def adhd_test(request):
    if 'role' in request.session:
        return render(request, 'adhd_test.html')
    messages.error(request, 'You must be signed in to access this page.')
    return redirect('home')


@csrf_exempt
def start_adhd_test(request):
    """Handle form submission and start the ADHD test."""
    if request.method == 'POST':
        try:
            data    = json.loads(request.body)
            name    = data.get('name', '').strip()
            age     = data.get('age', '').strip()
            consent = data.get('consent', False)

            if not name or not age or not consent:
                return JsonResponse({'success': False, 'error': 'Please fill all fields and provide consent'})

            try:
                age = int(age)
                if age < 6 or age > 12:
                    return JsonResponse({'success': False, 'error': 'Age must be between 6 and 12 years'})
            except ValueError:
                return JsonResponse({'success': False, 'error': 'Invalid age format'})

            request.session['adhd_user_name'] = name
            request.session['adhd_user_age']  = age

            global _tracker
            _tracker = ADHDTracker()

            return JsonResponse({'success': True, 'message': 'Test started successfully', 'test_duration': 30})

        except Exception as e:
            logger.error(f"Error starting ADHD test: {e}")
            return JsonResponse({'success': False, 'error': f'Error starting test: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


@csrf_exempt
def process_adhd_frame(request):
    """Process individual video frames for ADHD testing."""
    global _tracker

    if request.method == 'POST':
        try:
            data       = json.loads(request.body)
            frame_data = data.get('frame', '')

            if not frame_data or not _tracker:
                return JsonResponse({'success': False, 'error': 'No frame data or tracker not initialized'})

            image_data = base64.b64decode(frame_data.split(',')[1])
            np_arr     = np.frombuffer(image_data, np.uint8)
            frame      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                return JsonResponse({'success': False, 'error': 'Failed to decode image'})

            metrics = _tracker.process_frame(frame)
            if metrics is None:
                return JsonResponse({'success': False, 'error': 'No face detected or processing error'})

            return JsonResponse({'success': True, 'metrics': metrics, 'frame_count': _tracker.total_frames})

        except Exception as e:
            logger.error(f"Error processing ADHD frame: {e}")
            return JsonResponse({'success': False, 'error': f'Processing error: {str(e)}'})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})


def get_adhd_results(request):
    """Get final results after ADHD test completion."""
    global _tracker

    if not _tracker:
        logger.warning("ADHD Results requested but no tracker exists")
        return JsonResponse({'success': False, 'error': 'No test in progress'})

    try:
        # Get final metrics from tracker
        final_metrics = _tracker.get_final_metrics()
        average_attention = final_metrics['average_attention']

        # Get user info from session
        name = request.session.get('adhd_user_name', 'Unknown')
        age = request.session.get('adhd_user_age', 0)
        username = request.session.get('username', 'unknown_user')

        logger.info(f"Generating ADHD result for: {name}, Age: {age}, User: {username}")

        # Save record in database
        record = adhd_records.objects.create(
            name=name,
            age=age,
            score=average_attention,
            date=timezone.now(),
            user=username,
        )

        # Debug: print saved record date
        logger.info(f"Record saved in DB with date: {record.date}")

        # ADHD risk logic
        has_adhd = average_attention < 40
        result_text = (
            "Potential ADHD indicators detected"
            if has_adhd
            else "No significant ADHD indicators detected"
        )

        if average_attention < 30:
            risk_level = "High"
            recommendation = "Consult with a healthcare professional for comprehensive evaluation"
        elif average_attention < 40:
            risk_level = "Moderate"
            recommendation = "Monitor behavior and consider professional assessment"
        else:
            risk_level = "Low"
            recommendation = "Continue regular monitoring"

        # Format test date from database record
        from django.utils.timezone import localtime

        test_date = localtime(record.date).strftime('%Y-%m-%d %H:%M:%S')

        print(f"ADHD Test completed for dddd{name}. Score: {average_attention:.1f}, Risk Level: {risk_level}, Date: {test_date}")
        print(test_date)
        # Send alert email
        _try_send_email('adhd', record, request)

        # Result data sent to frontend
        result_data = {
            'success': True,
            'result': {
                'name': name,
                'age': age,
                'average_attention': average_attention,
                'average_blink_rate': final_metrics['average_blink_rate'],
                'average_gaze_instability': final_metrics['average_gaze_instability'],
                'total_frames': final_metrics['total_frames'],
                'test_duration': final_metrics['test_duration'],
                'total_blinks': final_metrics.get('total_blinks', 0),
                'has_adhd': has_adhd,
                'result_text': result_text,
                'risk_level': risk_level,
                'recommendation': recommendation,
                'attention_scores': final_metrics.get('attention_scores', []),
                'record_id': record.id,
                'test_date': test_date,   # Date sent to frontend
            }
        }

        logger.info(f"ADHD Result JSON prepared successfully for record ID: {record.id}")

        # Reset tracker after test completion
        _tracker = None

        return JsonResponse(result_data)

    except Exception as e:
        logger.error(f"Error getting ADHD results: {str(e)}")
        return JsonResponse({
            'success': False,
            'error': f'Error generating results: {str(e)}'
        })
    
def reset_adhd_test(request):
    """Reset the ADHD test."""
    global _tracker
    _tracker = None
    request.session.pop('adhd_user_name', None)
    request.session.pop('adhd_user_age', None)
    return JsonResponse({'success': True, 'message': 'Test reset successfully'})


# ──────────────────────────────────────────────────────────────────────────────
# REPORTS
# ──────────────────────────────────────────────────────────────────────────────

def reports(request):
    if 'role' not in request.session:
        messages.error(request, 'You must be signed in to access reports.')
        return redirect('home')

    user_role = request.session['role']
    username  = request.session['username']

    if user_role == 'teacher':
        adhd_data     = adhd_records.objects.all()
        autism_data   = autism_records.objects.all()
        dyslexia_data = dyslexia_records.objects.all()
    else:
        adhd_data     = adhd_records.objects.filter(user=username)
        autism_data   = autism_records.objects.filter(user=username)
        dyslexia_data = dyslexia_records.objects.filter(user=username)

    adhd_stats = {
        'total'    : adhd_data.count(),
        'avg_score': adhd_data.aggregate(Avg('score'))['score__avg'] or 0,
        'max_score': adhd_data.aggregate(Max('score'))['score__max'] or 0,
        'min_score': adhd_data.aggregate(Min('score'))['score__min'] or 0,
    }

    autism_stats = {
        'total'   : autism_data.count(),
        'low'     : autism_data.filter(severity__iexact='Low').count(),
        'moderate': autism_data.filter(severity__iexact='Mild').count(),
        'high'    : autism_data.filter(severity__iexact='Severe').count(),
    }

    dyslexia_stats = {
        'total'    : dyslexia_data.count(),
        'avg_score': dyslexia_data.aggregate(Avg('irregularity_score'))['irregularity_score__avg'] or 0,
        'avg_time' : dyslexia_data.aggregate(Avg('time_taken'))['time_taken__avg'] or 0,
    }

    context = {
        'adhd_records'    : adhd_data,
        'autism_records'  : autism_data,
        'dyslexia_records': dyslexia_data,
        'user_role'       : user_role,
        'username'        : username,
        'adhd_stats'      : adhd_stats,
        'autism_stats'    : autism_stats,
        'dyslexia_stats'  : dyslexia_stats,
    }

    return render(request, 'reports.html', context)