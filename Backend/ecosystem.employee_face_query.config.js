module.exports = {
  apps: [
    {
      name: 'employee-face-query',
      cwd: '/root/Backend',
      script: 'employee_face_query.py',
      args: 'serve',
      interpreter: '/root/Backend/venv/bin/python',
      exec_mode: 'fork',
      instances: 1,
      autorestart: true,
      watch: false,
      env: {
        NODE_ENV: 'production'
      }
    }
  ]
};


