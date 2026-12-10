package ai.spamshield.mobile

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.os.Build

object Notifications {
    fun show(context: Context, title: String, message: String) {
        val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= 26) manager.createNotificationChannel(NotificationChannel("detections", "Spam detections", NotificationManager.IMPORTANCE_DEFAULT))
        val builder = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(context, "detections") else Notification.Builder(context)
        manager.notify((System.currentTimeMillis() % Int.MAX_VALUE).toInt(), builder
            .setSmallIcon(android.R.drawable.ic_dialog_alert).setContentTitle(title).setContentText(message).setAutoCancel(true).build())
    }
}
