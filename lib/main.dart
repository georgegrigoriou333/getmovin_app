import 'package:flutter/material.dart';

import 'screens/home_page.dart';

void main() {
  runApp(const GetMovinApp());
}

class GetMovinApp extends StatelessWidget {
  const GetMovinApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'getMovin App',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.green),
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}
