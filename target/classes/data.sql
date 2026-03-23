INSERT INTO users (email, password, name, role, created_at) VALUES 
('coach@tactimind.com', '$2a$10$wO8q9rP2gS1P90o84/Qk9ep7N16OQpE6d7H/IfA08.yA26x2k/L8O', 'Head Coach', 'USER', CURRENT_TIMESTAMP),
('analyst@tactimind.com', '$2a$10$wO8q9rP2gS1P90o84/Qk9ep7N16OQpE6d7H/IfA08.yA26x2k/L8O', 'Data Analyst', 'USER', CURRENT_TIMESTAMP),
('scout@tactimind.com', '$2a$10$wO8q9rP2gS1P90o84/Qk9ep7N16OQpE6d7H/IfA08.yA26x2k/L8O', 'Chief Scout', 'USER', CURRENT_TIMESTAMP);
-- Password for all is "password"

INSERT INTO matches (home_team, away_team, match_date, status, score) VALUES 
('PSG', 'Bayern Munich', '2026-03-10T20:00:00', 'FINISHED', '2-1');

INSERT INTO match_stats (match_id, possession, xg, passes, possession_str, xgstr, passes_str, pressing_time_str) VALUES 
(1, 45, 1.8, 450, '45% - 55%', '1.8 - 1.2', '450 - 520', '12m - 8m');

INSERT INTO match_events (match_id, event_minute, type, label, team) VALUES 
(1, 12, 'GOAL', 'Goal by Mbappe', 'HOME'),
(1, 34, 'CARD_YELLOW', 'Yellow card for Kimmich', 'AWAY'),
(1, 45, 'TACTICAL', 'Formation change 4-3-3', 'HOME'),
(1, 67, 'GOAL', 'Goal by Musiala', 'AWAY'),
(1, 88, 'GOAL', 'Goal by Dembele', 'HOME');

-- Formations
INSERT INTO formations (name, positions_json) VALUES 
('4-3-3', '{"0": {"x": 50, "y": 90}, "1": {"x": 20, "y": 70}, "2": {"x": 40, "y": 70}, "3": {"x": 60, "y": 70}, "4": {"x": 80, "y": 70}, "5": {"x": 30, "y": 50}, "6": {"x": 50, "y": 50}, "7": {"x": 70, "y": 50}, "8": {"x": 25, "y": 20}, "9": {"x": 50, "y": 15}, "10": {"x": 75, "y": 20}}'),
('4-2-3-1', '{"0": {"x": 50, "y": 90}, "1": {"x": 20, "y": 70}, "2": {"x": 40, "y": 70}, "3": {"x": 60, "y": 70}, "4": {"x": 80, "y": 70}, "5": {"x": 40, "y": 50}, "6": {"x": 60, "y": 50}, "7": {"x": 25, "y": 30}, "8": {"x": 50, "y": 30}, "9": {"x": 75, "y": 30}, "10": {"x": 50, "y": 15}}');

-- Players (PSG Starting 11)
INSERT INTO players (name, position, rating, pos_x, pos_y, locked, synergy, club, age, nationality) VALUES 
('G. Donnarumma', 'GK', 87, 50, 90, false, 85, 'PSG', 25, 'Italy'),
('N. Mendes', 'DF', 84, 20, 70, false, 88, 'PSG', 21, 'Portugal'),
('Marquinhos', 'DF', 87, 40, 70, false, 90, 'PSG', 29, 'Brazil'),
('M. Skriniar', 'DF', 84, 60, 70, false, 82, 'PSG', 29, 'Slovakia'),
('A. Hakimi', 'DF', 84, 80, 70, false, 89, 'PSG', 25, 'Morocco'),
('Vitinha', 'MF', 82, 30, 50, false, 86, 'PSG', 24, 'Portugal'),
('M. Ugarte', 'MF', 81, 50, 50, false, 84, 'PSG', 22, 'Uruguay'),
('W. Zaire-Emery', 'MF', 80, 70, 50, false, 87, 'PSG', 18, 'France'),
('K. Mbappe', 'FW', 91, 25, 20, false, 95, 'PSG', 25, 'France'),
('G. Ramos', 'FW', 80, 50, 15, false, 80, 'PSG', 22, 'Portugal'),
('O. Dembele', 'FW', 83, 75, 20, false, 85, 'PSG', 26, 'France');

-- Scout Players
INSERT INTO scout_players (name, age, club, position, nationality, rating, adaptability, speed, endurance, market_value, trending) VALUES 
('L. Yamal', 16, 'Barcelona', 'FW', 'Spain', 82, 90, 88, 75, 75.0, true),
('J. Bellingham', 20, 'Real Madrid', 'MF', 'England', 89, 95, 82, 92, 150.0, true),
('A. Davies', 23, 'Bayern Munich', 'DF', 'Canada', 85, 80, 96, 88, 70.0, false),
('E. Haaland', 23, 'Man City', 'FW', 'Norway', 91, 85, 89, 85, 180.0, true),
('W. Saliba', 22, 'Arsenal', 'DF', 'France', 86, 88, 78, 85, 80.0, false);
